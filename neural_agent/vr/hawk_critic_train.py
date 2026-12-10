"""Fit the Hawk advantage critic on collected decision targets.

The critic regresses the empirical advantage vector stored in every collected
row, so the collector can mix it into the rollout estimate and cut variance
without adding bias. Runs two epochs by default and exports TorchScript.
"""
import argparse
import json
import sys
from pathlib import Path

import os

import numpy as np
import torch
import torch.nn.functional as F

from .fit import configure_device
from .hawk_replay import load_all, load_reservoir
from .observations import collate
from .value_critic import build_critic


def build_dataset(rows):
    obs = [r[0] for r in rows]
    adv = torch.tensor([r[1] for r in rows], dtype=torch.float32)
    return obs, adv


def masked_loss(pred, target, legal, huber_delta=0.08):
    count = legal.float().sum().clamp_min(1.0)
    mse = ((pred - target) ** 2).masked_fill(~legal, 0).sum() / count
    hub = F.huber_loss(pred, target, delta=huber_delta, reduction="none").masked_fill(~legal, 0).sum() / count
    return 0.5 * mse + 0.08 * hub


def report(model, obs, adv, dev, batch=512):
    sse = sst = count = 0.0
    sq = 0.0
    total = mean = 0.0
    with torch.no_grad():
        for k in range(0, len(obs), batch):
            x = collate(obs[k:k + batch], dev)
            a = adv[k:k + batch].to(dev)
            legal = x[-1]
            p = model(*x).float()
            diff = (p - a).masked_fill(~legal, 0)
            sse += float((diff ** 2).sum())
            sq += float(diff.sum())
            total += float(a.masked_fill(~legal, 0).sum())
            count += float(legal.float().sum())
    mean = total / max(count, 1.0)
    with torch.no_grad():
        for k in range(0, len(obs), batch):
            x = collate(obs[k:k + batch], dev)
            a = adv[k:k + batch].to(dev)
            legal = x[-1]
            sst += float(((a - mean) ** 2).masked_fill(~legal, 0).sum())
    return {"mse": sse / max(count, 1.0), "r2": 1.0 - sse / max(sst, 1e-9),
            "mean_abs": abs(sq) / max(count, 1.0), "target_mean": mean, "entries": int(count)}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    socket_path = os.environ.get("HAWK_POOL_SOCKET")
    if socket_path and os.environ.get("HAWK_POOL_INSIDE") != "1":
        from .hawk_pool_client import call
        pool_env = {k: os.environ[k] for k in ("HAWK_TRAIN_CRITIC", "HAWK_CRITIC", "HAWK_CRITIC_BLEND") if k in os.environ}
        reply = call(socket_path, {"id": 0, "env": pool_env, "cmd": "critic", "args": argv})
        if reply.get("error"):
            raise SystemExit(reply["error"])
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rows", type=Path)
    p.add_argument("out", type=Path, help="TorchScript critic path")
    p.add_argument("--holdout", type=Path, default=None)
    p.add_argument("--init", type=Path, default=None, help="policy checkpoint to warm start from")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--reservoir", type=int, default=5_000_000)
    p.add_argument("--seed", type=int, default=20261231)
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)

    dev = configure_device(a.device, 2)
    corpus = load_reservoir(a.rows, a.reservoir, a.seed)
    obs, adv = build_dataset(corpus.rows)
    hold_obs, hold_adv = (build_dataset(load_all(a.holdout)) if a.holdout else (obs, adv))
    if not obs:
        raise SystemExit("empty critic corpus")

    model = build_critic().to(dev)
    if a.init is not None:
        source = torch.jit.load(str(a.init), map_location=dev).state_dict()
        missing, unexpected = model.load_state_dict(source, strict=False)
        print(json.dumps({"init": str(a.init), "missing": len(missing), "unexpected": len(unexpected)}),
              file=sys.stderr, flush=True)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    rng = np.random.default_rng(a.seed ^ 0x5EED)
    print(json.dumps({"critic_rows": len(obs), "holdout_rows": len(hold_obs), "epochs": a.epochs}),
          file=sys.stderr, flush=True)
    history = []
    best = None
    best_mse = float("inf")
    for epoch in range(1, a.epochs + 1):
        perm = rng.permutation(len(obs))
        loss_sum = steps = 0
        for k in range(0, len(perm), a.batch):
            ix = torch.tensor(perm[k:k + a.batch], dtype=torch.long)
            x = collate([obs[i] for i in ix], dev)
            legal = x[-1]
            target = adv[ix].to(dev)
            pred = model(*x).float()
            loss = masked_loss(pred, target, legal)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            opt.step()
            loss_sum += float(loss.detach()) * len(ix)
            steps += 1
        model.eval()
        metrics = report(model, hold_obs, hold_adv, dev)
        model.train()
        row = dict(epoch=epoch, loss=loss_sum / max(1, len(perm)),
                   validation_loss=metrics["mse"], accuracy=metrics["r2"], rows=len(obs))
        history.append(row)
        print(json.dumps({"critic": row, "holdout": metrics}), file=sys.stderr, flush=True)
        if metrics["mse"] < best_mse:
            best_mse = metrics["mse"]
            best = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best is not None:
        model.load_state_dict(best)
    model.eval()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    scripted = torch.jit.script(model)
    torch.jit.save(scripted, str(a.out))
    (a.out.parent / "critic-history.json").write_text(json.dumps(history, indent=2))
    print(json.dumps({"saved": str(a.out), "parameters": sum(q.numel() for q in model.parameters())}))


if __name__ == "__main__":
    main()
