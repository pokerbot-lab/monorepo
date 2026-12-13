"""Distill a frozen V2 policy into the wider V3 policy."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .fit import configure_device
from .hawk_replay import load_reservoir
from .networks_v3 import build_v3_policy
from .observations import collate


def teacher_probs(model, x, temperature, stored=None):
    if stored is None:
        with torch.inference_mode():
            probabilities = model(*x).float()
    else:
        probabilities = stored.float()
    logits = probabilities.clamp_min(1e-12).log()
    return torch.softmax(logits / temperature, -1)


def evaluate(model, teacher, rows, dev, temperature, batch=512, stored_targets=False):
    total = ce = correct = eligible = entropy = 0.0
    with torch.inference_mode():
        for k in range(0, len(rows), batch):
            chunk = rows[k:k + batch]
            x = collate([r[0] for r in chunk], dev)
            legal = x[-1]
            stored = torch.tensor([r[1] for r in chunk], dtype=torch.float32, device=dev) if stored_targets else None
            target = teacher_probs(teacher, x, temperature, stored).masked_fill(~legal, 0.0)
            target = target / target.sum(1, keepdim=True).clamp_min(1e-12)
            probabilities = model(*x).float().masked_fill(~legal, 0.0)
            logp = probabilities.clamp_min(1e-12).log().masked_fill(~legal, -torch.inf)
            n = len(target)
            ce += float(-(target * logp.masked_fill(~legal, 0.0)).sum())
            correct += int((probabilities.argmax(1) == target.argmax(1)).sum())
            entropy += float(-(probabilities.clamp_min(1e-12).log() * probabilities).sum())
            eligible += n
            total += n
    return {"cross_entropy": ce / max(1, total), "top1": correct / max(1, eligible),
            "entropy": entropy / max(1, total), "rows": int(total)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rows", type=Path, help="source corpus with observation rows")
    p.add_argument("teacher", type=Path, help="frozen V2 TorchScript policy")
    p.add_argument("out", type=Path, help="output V3 TorchScript policy")
    p.add_argument("--reservoir", type=int, default=1_500_000)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-min", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--temperature", type=float, default=1.05)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=20261231)
    p.add_argument("--api", default="")
    p.add_argument("--init", type=Path, default=None, help="optional V3 checkpoint to continue")
    p.add_argument("--blocks", type=int, default=4, help="transformer blocks (8 gives ~6.7M params)")
    p.add_argument("--derived", action="store_true", help="build the widened input model")
    p.add_argument("--duplicate-from", type=Path, default=None,
                   help="load a smaller V3 teacher and duplicate its blocks into the wider stack")
    p.add_argument("--stored-targets", action="store_true", help="use the corpus target probabilities as the teacher")
    a = p.parse_args()

    dev = configure_device(a.device, 2)
    corpus = load_reservoir(a.rows, a.reservoir, a.seed)
    if len(corpus.rows) < 1000:
        raise SystemExit(f"distillation corpus too small: {len(corpus.rows)}")
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(len(corpus.rows))
    hold_n = max(1, len(order) // 10)
    hold = [corpus.rows[i] for i in order[:hold_n]]
    train = [corpus.rows[i] for i in order[hold_n:]]

    teacher = torch.jit.load(str(a.teacher), map_location=dev).eval()
    for q in teacher.parameters():
        q.requires_grad_(False)
    if a.init is not None and a.blocks == 4 and not a.derived:
        model = torch.jit.load(str(a.init), map_location=dev)
        for q in model.parameters():
            q.requires_grad_(True)
    else:
        model = build_v3_policy(derived=a.derived, blocks=a.blocks).to(dev)
    if a.duplicate_from is not None:
        src = torch.jit.load(str(a.duplicate_from), map_location=dev).state_dict()
        dst = model.state_dict()
        for name, tensor in dst.items():
            if name.startswith("encoder.encoder.layers."):
                idx = int(name.split(".")[3])
                base = idx if idx < a.blocks // 2 else idx - a.blocks // 2
                key = name.replace(f"layers.{idx}.", f"layers.{base}.")
                if key in src and src[key].shape == tensor.shape:
                    dst[name] = src[key]
            elif name in src and src[name].shape == tensor.shape:
                dst[name] = src[name]
        model.load_state_dict(dst)
        print(json.dumps({"duplicate_from": str(a.duplicate_from), "blocks": a.blocks}), flush=True)
    parameters = sum(q.numel() for q in model.parameters())
    print(json.dumps({"rows": len(corpus.rows), "train": len(train), "holdout": len(hold),
                      "parameters": parameters}), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps_per_epoch = max(1, (len(train) + a.batch - 1) // a.batch)
    total_steps = steps_per_epoch * a.epochs
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=a.lr_min)
    history = []
    step = 0
    for epoch in range(1, a.epochs + 1):
        model.train()
        perm = rng.permutation(len(train))
        loss_sum = 0.0
        batches = 0
        for k in range(0, len(perm), a.batch):
            indices = perm[k:k + a.batch]
            x = collate([train[i][0] for i in indices], dev)
            legal = x[-1]
            stored = torch.tensor([train[i][1] for i in indices], dtype=torch.float32, device=dev) if a.stored_targets else None
            target = teacher_probs(teacher, x, a.temperature, stored).masked_fill(~legal, 0.0)
            target = target / target.sum(1, keepdim=True).clamp_min(1e-12)
            logits = model.feature_logits(*x, model.features(x[0]))
            logp = logits.masked_fill(~legal, -torch.inf).log_softmax(-1)
            loss = -(target * logp.masked_fill(~legal, 0.0)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            schedule.step()
            step += 1
            loss_sum += float(loss.detach())
            batches += 1
            if step % 100 == 0:
                print(json.dumps({"step": step, "steps": total_steps, "loss": loss_sum / batches,
                                  "lr": schedule.get_last_lr()[0]}), flush=True)
        metrics = evaluate(model, teacher, hold, dev, a.temperature, stored_targets=a.stored_targets)
        row = {"epoch": epoch, "train_loss": loss_sum / max(1, batches), "holdout": metrics}
        history.append(row)
        print(json.dumps(row), flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    torch.jit.script(model).save(str(a.out))
    (a.out.parent / "distill-history.json").write_text(json.dumps(history, indent=2))
    print(json.dumps({"out": str(a.out), "parameters": parameters}), flush=True)


if __name__ == "__main__":
    main()
