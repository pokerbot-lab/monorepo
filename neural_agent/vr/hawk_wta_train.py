"""Fit the win-probability table from hand-boundary records.

Each record is one tournament: pre-blind stacks at every hand boundary and the
seat that eventually won. The table is the empirical P(win | stack), smoothed
with a Laplace prior and forced to be monotone, so it can replace chip EV as
the terminal value in the collector.
"""
import argparse
import json
import sys
from collections import defaultdict


def load(path):
    tournaments = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            tournaments.append((row["s"], int(row["w"])))
    return tournaments


def fit(tournaments, total, bucket=10, prior=2.0):
    if total <= 0:
        raise SystemExit("total chips must be positive")
    wins = defaultdict(float)
    seen = defaultdict(float)
    for boundaries, winner in tournaments:
        for stacks in boundaries:
            for seat, stack in enumerate(stacks):
                if stack <= 0:
                    continue
                key = min(total, max(0, int(float(stack) // bucket) * bucket))
                seen[key] += 1
                if seat == winner:
                    wins[key] += 1
    if not seen:
        raise SystemExit("no boundary samples")
    # Laplace-smoothed rate per bucket, blended with the analytic share so a
    # thin bucket falls back to stack share instead of a noisy extreme.
    keys = sorted(seen)
    rate = {}
    for key in keys:
        n = seen[key]
        share = key / total
        rate[key] = (wins[key] + prior * share) / (n + prior)
    # Monotone in the stack: cumulative max, then cumulative min from the top.
    nxt = -1.0
    for key in keys:
        if rate[key] < nxt:
            rate[key] = nxt
        nxt = rate[key]
    nxt = 2.0
    for key in reversed(keys):
        if rate[key] > nxt:
            rate[key] = nxt
        nxt = rate[key]
    table = [0.0] * (total + 1)
    for chips in range(total + 1):
        if keys and chips <= keys[0]:
            table[chips] = rate[keys[0]] * (chips / keys[0] if keys[0] else 0.0)
            continue
        if keys and chips >= keys[-1]:
            rest = (chips - keys[-1]) / max(1, total - keys[-1])
            table[chips] = rate[keys[-1]] + (1.0 - rate[keys[-1]]) * rest
            continue
        # piecewise linear between neighbouring buckets
        lo = max(k for k in keys if k <= chips)
        hi = min(k for k in keys if k >= chips)
        if lo == hi:
            table[chips] = rate[lo]
            continue
        t = (chips - lo) / float(hi - lo)
        table[chips] = rate[lo]*(1-t) + rate[hi]*t
    # Keep the analytic endpoints exact: busted seats never win.
    table[0] = 0.0
    for chips in range(total + 1):
        if table[chips] < 0:
            table[chips] = 0.0
        if table[chips] > 1:
            table[chips] = 1.0
    return table, len(seen), sum(seen.values())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records")
    p.add_argument("out")
    p.add_argument("--total", type=int, default=1500, help="chips in play")
    p.add_argument("--bucket", type=int, default=10)
    p.add_argument("--prior", type=float, default=2.0)
    a = p.parse_args(argv)
    tournaments = load(a.records)
    table, buckets, samples = fit(tournaments, a.total, a.bucket, a.prior)
    json.dump({"total": a.total, "p": table}, open(a.out, "w"))
    print(json.dumps({"tournaments": len(tournaments), "buckets": buckets, "samples": samples,
                      "chips_500": round(table[500], 4), "chips_1000": round(table[1000], 4),
                      "chips_1500": round(table[1500], 4)}))


if __name__ == "__main__":
    main()
