"""Ten mirror-ascent passes over collected Hawk external-sampling rows."""
import argparse
import base64
import json
from pathlib import Path

import numpy as np
import torch

from .fit import configure_device
from .observations import collate


def load_rows(path, limit):
    obs, adv = [], []
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            obs.append(base64.b64decode(r["o"], validate=True))
            adv.append(r["a"])
            if len(obs) >= limit:
                break
    return obs, torch.tensor(adv, dtype=torch.float32)


def evaluate(model, obs, adv, dev, batch=256):
    total = n = 0
    entropy = 0.
    with torch.inference_mode():
        for k in range(0, len(obs), batch):
            x = collate(obs[k:k + batch], dev)
            a = adv[k:k + batch].to(dev)
            p = model(*x).float()
            total += float((p * a).sum())
            entropy -= float((p * p.clamp_min(1e-12).log()).sum())
            n += len(obs[k:k + batch])
    return {"value": total / n, "entropy": entropy / n}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rows", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rows-limit", type=int, default=200000)
    p.add_argument("--iterations", type=int, default=10)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--microbatch", type=int, default=256)
    p.add_argument("--eta", type=float, default=0.1)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    dev = configure_device(a.device, 2)
    obs, adv = load_rows(a.rows, a.rows_limit)
    rng = np.random.default_rng(20261231)
    order = rng.permutation(len(obs))
    hold = order[:max(1, len(order) // 10)]
    train = order[max(1, len(order) // 10):]
    train_obs = [obs[i] for i in train]
    train_adv = adv[train]
    hold_obs = [obs[i] for i in hold]
    hold_adv = adv[hold]
    model = torch.jit.load(str(a.model), map_location=dev)
    for q in model.parameters():
        q.requires_grad_(True)
    model.train()
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=3e-4)
    a.out.mkdir(parents=True, exist_ok=True)
    history = []
    for it in range(1, a.iterations + 1):
        perm = rng.permutation(len(train_obs))
        loss_sum = 0.
        steps = 0
        for k in range(0, len(perm), a.batch):
            ix = perm[k:k + a.batch]
            opt.zero_grad(set_to_none=True)
            logical = 0
            for j in range(0, len(ix), a.microbatch):
                sub = ix[j:j + a.microbatch]
                x = collate([train_obs[i] for i in sub], dev)
                target_adv = train_adv[sub].to(dev)
                legal = x[-1]
                with torch.no_grad():
                    p = model(*x).float().clamp_min(1e-12)
                    logp = torch.where(legal, p.log(), torch.zeros_like(p))
                    scale = target_adv.std().clamp_min(1e-6)
                    target = torch.softmax(logp + a.eta * target_adv / scale, -1)
                p = model(*x).float().clamp_min(1e-12)
                logp = torch.where(legal, p.log(), torch.zeros_like(p))
                loss = -(target * logp).sum(1).mean()
                (loss * len(sub) / len(ix)).backward()
                logical += len(sub)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            loss_sum += float(loss)
            steps += 1
        model.eval()
        metrics = evaluate(model, hold_obs, hold_adv, dev)
        model.train()
        row = dict(iteration=it, train_loss=loss_sum / steps, holdout=metrics)
        history.append(row)
        torch.jit.save(model, str(a.out / f"model-{it}.pt"))
        (a.out / "history.json").write_text(json.dumps(history, indent=2))
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
