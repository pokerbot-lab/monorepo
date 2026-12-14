"""Distil a probability-space blend of two Hawk policies into one.

The blend target is (1-a)*teacher_a + a*teacher_b per observation, fitted with
cross entropy against a warm-started student. Used to pull the main policy
towards a fresh best response without discarding the base policy's defence:
a 100% copy of the BR is exploitable by a counter-best-response, while the
mixture keeps the parent where the BR is uncertain.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .fit import configure_device
from .hawk_replay import load_all, load_reservoir
from .observations import collate


def dataset(rows):
    return [r[0] for r in rows]


def masked_cross_entropy(target, probabilities, legal):
    logp = probabilities.clamp_min(1e-12).log().masked_fill(~legal, 0.0)
    return -(target * logp).sum(1)


def evaluate(model, teachers, weights, obs, dev, batch=512):
    ce = correct = eligible = 0.0
    n = 0
    with torch.no_grad():
        for k in range(0, len(obs), batch):
            x = collate(obs[k:k + batch], dev)
            legal = x[-1]
            p = model(*x).float()
            target = torch.zeros_like(p)
            for teacher, w in zip(teachers, weights):
                target += w * teacher(*x).float()
            ce += float(masked_cross_entropy(target, p, legal).sum())
            correct += float((p.argmax(1) == target.argmax(1)).float().sum())
            eligible += len(p)
            n += len(x[0])
    return {"cross_entropy": ce / max(1, n), "top1": correct / max(1, eligible)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rows", type=Path)
    p.add_argument("model", type=Path, help="warm-start policy")
    p.add_argument("out", type=Path)
    p.add_argument("--teachers", required=True, help="comma separated teacher policies")
    p.add_argument("--weights", default="0.65,0.35", help="teacher weights, same order")
    p.add_argument("--holdout", type=Path, default=None)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lr-min", type=float, default=3e-5)
    p.add_argument("--reservoir", type=int, default=1_500_000)
    p.add_argument("--seed", type=int, default=20261231)
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)

    dev = configure_device(a.device, 2)
    teachers = [torch.jit.load(t.strip(), map_location=dev).eval() for t in a.teachers.split(",") if t.strip()]
    weights = [float(w) for w in a.weights.split(",")]
    if len(teachers) != len(weights) or abs(sum(weights) - 1.0) > 1e-6:
        raise SystemExit("teacher count and weights must match and sum to one")
    corpus = load_reservoir(a.rows, a.reservoir, a.seed)
    obs = dataset(corpus.rows)
    if a.holdout:
        hold = dataset(load_all(a.holdout))
    else:
        count = min(4096, max(1, len(obs)//10))
        hold, obs = obs[:count], obs[count:]
        if not obs:
            raise ValueError("no training rows after holdout split")
    model = torch.jit.load(str(a.model), map_location=dev)
    for q in model.parameters():
        q.requires_grad_(True)
    model.train()
    for t in teachers:
        for q in t.parameters():
            q.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)
    steps_per_epoch = (len(obs) + a.batch - 1) // a.batch
    total = max(1, steps_per_epoch * a.epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total, eta_min=a.lr_min)
    rng = np.random.default_rng(a.seed ^ 0x0D15)
    print(json.dumps({"rows": len(obs), "holdout": len(hold), "steps": total,
                      "teachers": [str(t) for t in a.teachers.split(",")], "weights": weights}),
          file=sys.stderr, flush=True)
    history = []
    step = 0
    for epoch in range(1, a.epochs + 1):
        perm = rng.permutation(len(obs))
        loss_sum = 0.0
        for k in range(0, len(perm), a.batch):
            ix = perm[k:k + a.batch]
            x = collate([obs[i] for i in ix], dev)
            legal = x[-1]
            with torch.no_grad():
                target = torch.zeros((len(ix), legal.shape[1]), device=dev)
                for teacher, w in zip(teachers, weights):
                    target += w * teacher(*x).float()
            p = model(*x).float()
            loss = masked_cross_entropy(target, p, legal).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.detach())
            step += 1
        model.eval()
        metrics = evaluate(model, teachers, weights, hold, dev)
        model.train()
        row = {"epoch": epoch, "loss": loss_sum / max(1, steps_per_epoch),
               "holdout": metrics, "steps": step}
        history.append(row)
        print(json.dumps(row), file=sys.stderr, flush=True)
    model.eval()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(model, str(a.out))
    (a.out.parent / "distill-history.json").write_text(json.dumps(history, indent=2))
    print(json.dumps({"saved": str(a.out), "parameters": sum(q.numel() for q in model.parameters())}))


if __name__ == "__main__":
    main()
