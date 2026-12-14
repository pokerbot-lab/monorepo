"""Is the learned value/critic good enough to steer a turn search?

Depth-limited search is only worth its cost if the leaf evaluator ranks the
available actions the way the true advantage does. This measures, on held-out
rows, how often the critic's argmax matches the empirical advantage's argmax,
and how much advantage is lost when the critic picks.
"""
import argparse
import json
import sys

import numpy as np
import torch

from .fit import configure_device
from .hawk_replay import load_all
from .hawk_v2_train import build_dataset, observation_street
from .observations import collate


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rows")
    p.add_argument("critic")
    p.add_argument("--street", type=int, default=2, help="0 preflop, 1 flop, 2 turn, 3 river; -1 all")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)

    dev = configure_device(a.device, 2)
    obs, adv, _ = build_dataset(load_all(a.rows))
    if a.street >= 0:
        keep = [i for i, o in enumerate(obs) if observation_street(o) == a.street]
        obs = [obs[i] for i in keep]
        adv = adv[torch.tensor(keep, dtype=torch.long)]
    print(json.dumps({"rows": len(obs), "street": a.street}), file=sys.stderr, flush=True)

    model = torch.jit.load(str(a.critic), map_location=dev).eval()
    agree = regret = total = 0.0
    with torch.no_grad():
        for k in range(0, len(obs), a.batch):
            x = collate(obs[k:k + a.batch], dev)
            legal = x[-1]
            pred = model(*x).float().masked_fill(~legal, -torch.inf)
            target = adv[k:k + a.batch].to(dev).masked_fill(~legal, -torch.inf)
            pick = pred.argmax(1)
            best = target.argmax(1)
            rows = torch.arange(len(pick), device=dev)
            agree += float((pick == best).float().sum())
            regret += float((target[rows, best] - target[rows, pick]).sum())
            total += len(pick)
    print(json.dumps({
        "rows": int(total),
        "top1_agreement": round(agree / max(1, total), 4),
        "mean_lost_advantage": round(regret / max(1, total), 5),
    }))


if __name__ == "__main__":
    main()
