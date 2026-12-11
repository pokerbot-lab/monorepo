"""PPO on full tournament outcomes against a fixed opponent.

The trajectory recorder in cmd/hawk-arena writes one line per tracked-seat
decision (observation, chosen slot, behaviour log-probability) and one result
line per tournament. The reward is the tournament result itself - the metric we
actually care about - instead of a noisy per-hand CFR advantage.

    collect:  hawk-arena --record rec.jsonl.gz --tournaments 20000 --players ...
    train:    python -m neural_agent.vr.hawk_ppo rec.jsonl.gz model.pt out.pt
"""
import argparse
import base64
import gzip
import json
import sys
from collections import defaultdict

import numpy as np
import torch

from .fit import configure_device
from .observations import collate


def load_records(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    decisions = []
    results = {}
    with opener(path, "rt") as f:
        for line in f:
            row = json.loads(line)
            if row["k"] == "d":
                decisions.append((row["t"], base64.b64decode(row["o"]), int(row["a"]), float(row["lp"])))
            else:
                results[row["t"]] = (float(row["r"]), int(row["w"]))
    return decisions, results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records")
    p.add_argument("model")
    p.add_argument("out")
    p.add_argument("--reward", choices=["win", "chips"], default="win")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--entropy", type=float, default=0.003)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=20261231)
    a = p.parse_args(argv)

    dev = configure_device(a.device, 2)
    decisions, results = load_records(a.records)
    if not decisions or not results:
        raise SystemExit("empty trajectory buffer")

    rewards = []
    for tour, _, _, _ in decisions:
        profit, win = results.get(tour, (0.0, 0))
        rewards.append(win if a.reward == "win" else profit)
    rewards = np.asarray(rewards, dtype=np.float32)
    baseline = float(np.mean([w for _, w in results.values()]))
    advantages = torch.from_numpy(rewards - baseline).float()
    print(json.dumps({"decisions": len(decisions), "tournaments": len(results),
                      "win_rate": baseline, "reward_std": float(rewards.std())}),
          file=sys.stderr, flush=True)

    model = torch.jit.load(str(a.model), map_location=dev)
    for q in model.parameters():
        q.requires_grad_(True)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)
    obs = [d[1] for d in decisions]
    actions = torch.tensor([d[2] for d in decisions], dtype=torch.long)
    old_logp = torch.tensor([d[3] for d in decisions], dtype=torch.float32)
    rng = np.random.default_rng(a.seed)

    stats = defaultdict(float)
    for epoch in range(1, a.epochs + 1):
        perm = rng.permutation(len(obs))
        for k in range(0, len(perm), a.batch):
            ix = perm[k:k + a.batch]
            x = collate([obs[i] for i in ix], dev)
            legal = x[-1]
            act = actions[ix].to(dev)
            adv = advantages[ix].to(dev)
            p = model(*x).float()
            logp = p.clamp_min(1e-12).log().gather(1, act[:, None]).squeeze(1)
            ratio = (logp - old_logp[ix].to(dev)).exp()
            unclipped = ratio * adv
            clipped = ratio.clamp(1 - a.clip, 1 + a.clip) * adv
            policy_loss = -torch.min(unclipped, clipped).mean()
            ent = -(p * p.clamp_min(1e-12).log() * legal).sum(1).mean()
            loss = policy_loss - a.entropy * ent
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                stats["loss"] += float(policy_loss)
                stats["entropy"] += float(ent)
                stats["kl"] += float((old_logp[ix].to(dev) - logp).mean())
                stats["clip_frac"] += float(((ratio - 1).abs() > a.clip).float().mean())
                stats["steps"] += 1
        print(json.dumps({"epoch": epoch, **{k: round(v / max(1, stats["steps"]), 5) for k, v in stats.items() if k != "steps"},
                          "steps": int(stats["steps"])}), file=sys.stderr, flush=True)
    model.eval()
    torch.jit.save(model, str(a.out))
    print(json.dumps({"saved": str(a.out)}))


if __name__ == "__main__":
    main()
