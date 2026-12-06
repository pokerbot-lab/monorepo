"""Paired CPU R/r pilot on sealed local artifacts. No optimizer or output is published."""
import argparse
import base64
import copy
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from ..proto.lab_pb2 import Observation
from .fit import Head, configure_device
from .losses import advantage_loss, cumulative_target, predictive_policy
from .observations import collate
from .playground_export import PlaygroundHeads


def verified(root, ref):
    p = root / ref["Name"]
    with p.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != ref["Digest"]:
            raise ValueError(f"unsealed input {p.name}")
    return p


def fit(root, labeler, seed, limit):
    dev = configure_device("cpu", 2)
    j = json.loads((root / "manifest.json").read_bytes())
    it, offset = j["iteration"], j["offset"]
    schedule = json.loads(verified(root, j["schedule"]).read_bytes())
    rows = [[], [], []]
    for ref in j["train"]:
        data = pq.ParquetFile(verified(root, ref))
        for batch in data.iter_batches(columns=["iteration","episode","step","relative_actor","active","lineup","observation","target"]):
            for row in batch.to_pylist():
                assert row["iteration"] == it
                if row["step"] < 0 or row["relative_actor"] != 0:
                    continue
                raw = row["observation"]
                obs = Observation.FromString(raw)
                jam = (row["active"] == 2 and row["step"] == 1 and obs.legal == 3 and obs.globals[0] == 0
                       and obs.globals[14] == 0 and list(obs.history[:3]) == [obs.globals[13],2,0]
                       and obs.globals[19+4*obs.globals[13]] == 2)
                rows[(row["lineup"] & 7)-1].append((raw, row["target"], row["episode"] if jam else None))
    for agent, group in enumerate(rows, 1):
        rng = np.random.default_rng(seed + agent)
        bank = [group[i] for i in rng.permutation(len(group))[:limit]]
        if len(bank) != limit:
            raise ValueError("pilot corpus too small")
        obs = [v[0] for v in bank]
        labels = torch.tensor([v[1] for v in bank], dtype=torch.float32)
        idx = [i for i,v in enumerate(bank) if v[2] is not None]
        if not idx:
            raise ValueError("no open shoves")
        inputs = []
        for i in idx:
            episode = bank[i][2]
            start = schedule[episode]
            inputs.append(dict(Seed=j["seed"], Iteration=it, Episode=episode, Traverser=start["Traverser"],
                               Boundary=start["Boundary"], Observation=base64.b64encode(obs[i]).decode()))
        out = subprocess.check_output([labeler], input=b"".join(json.dumps(x).encode()+b"\n" for x in inputs))
        delta = torch.tensor([json.loads(line) for line in out.splitlines()], dtype=torch.float64) / 1500
        models, states = {}, {}
        for role in ("R","r"):
            state = torch.load(verified(root, j["weights"][f"A{agent}-{role}"]), map_location=dev, weights_only=True)
            assert state["iteration"] == it-1 and state["role"] == role
            model, _ = Head(**state["head"]).build(role,dev)
            model.load_state_dict(state["model"])
            models[role],states[role] = model.eval(),state["adamw"]
        exact = labels.clone()
        with torch.no_grad():
            for i in range(0,len(idx),128):
                ix = idx[i:i+128]
                x = collate([obs[k] for k in ix], dev)
                sig = predictive_policy(models["R"](*x),models["r"](*x),x[-1],it+offset,2.3).double()
                sig /= sig.sum(1,keepdim=True)
                d = delta[i:i+len(ix)]
                exact[ix,0], exact[ix,1] = (-sig[:,1]*d).float(), (sig[:,0]*d).float()
        fitted = [[],[]]
        print(f"A{agent}: {len(idx)}/{limit} changed rows",flush=True)
        for role, epochs in [("R",6),("r",8)]:
            pair = [copy.deepcopy(models[role]).train() for _ in range(2)]
            opts = [torch.optim.AdamW(m.parameters(),foreach=False,fused=False) for m in pair]
            for opt in opts:
                opt.load_state_dict(copy.deepcopy(states[role]))
            for _ in range(epochs):
                order = rng.permutation(limit)
                for k in range(0,limit,256):
                    ix = order[k:k+256]
                    x = collate([obs[i] for i in ix],dev)
                    with torch.no_grad():
                        ys = [t[ix] for t in (labels,exact)]
                        if role == "R":
                            prev = models[role](*x)
                            ys = [cumulative_target(prev,y,x[-1],it+offset,2.3).clamp(-8,8) for y in ys]
                    for m,opt,y in zip(pair,opts,ys):
                        opt.zero_grad(set_to_none=True)
                        advantage_loss(m(*x),y,x[-1]).backward()
                        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                        opt.step()
            for h,m in zip(fitted,pair):
                h.append(m.eval())
        for name, pair in zip(("control","exact"),fitted):
            graph = torch.jit.script(PlaygroundHeads(*pair, 1/(1+(it+offset)**-2.3)).eval())
            graph.save(str(root / f"{name}-a{agent}.pt"))
        print(f"A{agent}: both fits complete",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("labeler")
    p.add_argument("--seed",type=int,default=20261231)
    p.add_argument("--rows",type=int,default=8192)
    a=p.parse_args()
    fit(a.root,a.labeler,a.seed,a.rows)
