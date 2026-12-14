"""Fit a V3 student to the actual masked policy played by Main0."""
import argparse
import base64
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch

from .fit import configure_device
from .hawk_pool_client import call
from .observations import collate


def read_teacher(path, count):
    splits = [([], []), ([], [])]
    seen = set()
    with path.open() as stream:
        for line in stream:
            tour = json.loads(line)
            seed = tour["tour"]
            if seed in seen:
                raise ValueError("duplicate tournament")
            seen.add(seed)
            obs, labels = splits[int(seed % 10 == 0)]
            for data, p in zip(tour["obs"] or [], tour["p"] or [], strict=True):
                obs.append(base64.b64decode(data, validate=True))
                labels.append(p)
    if len(seen) != count or not all(x[0] for x in splits):
        raise ValueError("incomplete teacher corpus")
    return [(obs, torch.tensor(p, dtype=torch.float32)) for obs, p in splits]


@torch.no_grad()
def metrics(model, valid, dev):
    obs, target = valid
    model.eval()
    pred = torch.cat([model(*collate(obs[i:i+256], dev)).cpu() for i in range(0, len(obs), 256)])
    kl = (target*(target.clamp_min(1e-12).log()-pred.clamp_min(1e-12).log())).sum(1).mean()
    if not torch.isfinite(kl):
        raise ValueError("non-finite imitation loss")
    return dict(kl=float(kl), top1=float((target.argmax(1) == pred.argmax(1)).float().mean()),
                tv=float((target-pred).abs().sum(1).mean()/2))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if os.getenv("HAWK_POOL_SOCKET") and not os.getenv("HAWK_POOL_INSIDE"):
        reply = call(os.environ["HAWK_POOL_SOCKET"], {"cmd": "imitate", "args": argv})
        if not reply.get("ok"):
            raise RuntimeError(reply)
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("teacher", type=Path)
    parser.add_argument("initial", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tours", type=int, default=98304)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--device", default="cuda")
    a = parser.parse_args(argv)
    dev = configure_device(a.device, 2)
    torch.manual_seed(260002)
    rng = np.random.default_rng(260002)
    (obs, labels), valid = read_teacher(a.teacher, a.tours)
    model = torch.jit.load(str(a.initial), map_location=dev)
    for p in model.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=8e-6)
    a.out.mkdir()
    history = []
    best = math.inf
    for step in range(a.steps+1):
        if step:
            ids = rng.integers(len(obs), size=256)
            x = collate([obs[i] for i in ids], dev)
            logits = model.feature_logits(*x, model.features(x[0]))
            logp = logits.masked_fill(~x[-1], -torch.inf).log_softmax(-1)
            loss = -(labels[ids].to(dev)*logp.masked_fill(~x[-1], 0)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            sched.step()
        if step % 2000 == 0 or step == a.steps:
            score = metrics(model, valid, dev)
            record = dict(step=step, train=len(obs), valid=len(valid[0]), **score)
            print(json.dumps(record), flush=True)
            history.append(record)
            (a.out/"history.json").write_text(json.dumps(history, indent=2))
            if score["kl"] < best:
                model.save(str(a.out/"model.pt"))
                best = score["kl"]
            model.train()
    if best >= history[0]["kl"]:
        raise ValueError("student failed to improve on initial teacher KL")


if __name__ == "__main__":
    main()
