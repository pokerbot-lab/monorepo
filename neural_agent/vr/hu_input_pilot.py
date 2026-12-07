"""V20 label pilot: same rows, frozen targets and AdamW; vary only actor inputs."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from .fit import Head, configure_device
from .losses import advantage_loss, cumulative_target
from .observations import collate
from .open_shove_pilot import verified
from .playground_export import PlaygroundHeads


VARIANTS = ("control", "price", "seat")


def train(root, rows_per_agent, seed, scalar=False):
    dev = configure_device("cpu", 2)
    j = json.loads((root / "manifest.json").read_bytes())
    it, offset = j["iteration"], j["offset"]
    groups = [[], [], []]
    for ref in j["train"]:
        f = pq.ParquetFile(verified(root, ref))
        for batch in f.iter_batches(columns=["iteration","episode","step","relative_actor","lineup","observation","target"]):
            for r in batch.to_pylist():
                assert r["iteration"] == it
                if r["step"] >= 0 and r["relative_actor"] == 0:
                    groups[(r["lineup"] & 7)-1].append((r["observation"],r["target"]))
    variants = ("control","equity") if scalar else VARIANTS
    receipt = dict(iteration=it, seed=seed, rows_per_agent=rows_per_agent, batch=256,
                   variants=list(variants), agents=[])
    if scalar:
        from .preflop_equity_input import EquityActor, random_hand_table
        table_seed = 20270109
        table = random_hand_table(table_seed)
        receipt.update(table_seed=table_seed,table_sha256=hashlib.sha256(table.numpy().tobytes()).hexdigest())
    for agent, group in enumerate(groups, 1):
        rng = np.random.default_rng(seed+agent)
        bank = [group[i] for i in rng.permutation(len(group))[:rows_per_agent]]
        if len(bank) != rows_per_agent:
            raise ValueError("insufficient fresh rows")
        obs = [v[0] for v in bank]
        target = torch.tensor([v[1] for v in bank],dtype=torch.float32)
        heads = {v: [] for v in variants}
        for role, epochs in [("R",6),("r",8)]:
            state = torch.load(verified(root,j["weights"][f"A{agent}-{role}"]),map_location=dev,weights_only=True)
            assert state["iteration"] == it-1 and state["role"] == role
            frozen,_ = Head(**state["head"]).build(role,dev)
            frozen.load_state_dict(state["model"])
            frozen.eval().requires_grad_(False)
            fits = []
            for name in variants:
                m = copy.deepcopy(frozen).requires_grad_(True).train()
                m.encoder.effective_hu_price = name == "price"
                m.canonical_hu = name == "seat"
                opt = torch.optim.AdamW(m.parameters(),foreach=False,fused=False)
                opt.load_state_dict(copy.deepcopy(state["adamw"]))
                if name == "equity":
                    m = EquityActor(m,table)
                    # Preserve every carried moment and its parameter association;
                    # only the zero-initialized projection needs fresh AdamW state.
                    opt.param_groups[0]["params"].append(m.projection.weight)
                    with torch.no_grad():
                        probe = collate(obs[:32],dev)
                        torch.testing.assert_close(m(*probe),frozen(*probe),rtol=0,atol=0)
                fits.append((m,opt))
            for _ in range(epochs):
                order = rng.permutation(len(bank))
                for k in range(0,len(order),256):
                    ix = order[k:k+256]
                    x = collate([obs[i] for i in ix],dev)
                    y = target[ix]
                    if role == "R":
                        with torch.no_grad():
                            y = cumulative_target(frozen(*x),y,x[-1],it+offset,2.3).clamp(-8,8)
                    for m,opt in fits:
                        opt.zero_grad(set_to_none=True)
                        advantage_loss(m(*x),y,x[-1]).backward()
                        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                        opt.step()
            for name,(m,_) in zip(variants,fits):
                heads[name].append(m.eval())
        digests = {}
        for name, pair in heads.items():
            path = root / f"{name}-a{agent}.pt"
            torch.jit.script(PlaygroundHeads(*pair, 1/(1+(it+offset)**-2.3)).eval()).save(str(path))
            digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        receipt["agents"].append(digests)
        print(f"A{agent}: {len(variants)} paired fits complete",flush=True)
    (root/"hu-fits.json").write_text(json.dumps(receipt,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--rows",type=int,default=8192)
    p.add_argument("--seed",type=int,default=20261231)
    p.add_argument("--scalar",action="store_true",help="control vs one preflop equity input; use a separate output directory")
    a=p.parse_args()
    train(a.root,a.rows,a.seed,a.scalar)
