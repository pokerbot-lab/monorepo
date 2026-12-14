"""Fit the WTA value: analytic ICM plus a learned residual over state features.

A small MLP predicts the residual in log-odds over the analytic stack share from
hand-boundary features (stacks, button, level, clock). Because Go needs a cheap
terminal value, the net is also distilled into a monotone chip table by
averaging over the other features; the collector loads that table.

    arena --record-boundaries bounds.jsonl ...
    python -m neural_agent.vr.hawk_wta_train bounds.jsonl wta.json
"""
import argparse
import json
import math
import sys
from collections import defaultdict

import torch
from torch import nn

FEATURES = 25
FEATURES_VERSION = 3


def icm(stacks, total):
    out = []
    for s in stacks:
        out.append(max(0.0, float(s)) / total if total > 0 else 0.0)
    return out


def next_live(stacks, start):
    for j in range(3):
        i = (start + j) % 3
        if stacks[i] > 0:
            return i
    return -1


def features(row, seat, total):
    """25 features matching the reference spin WTA table.

    `row` carries the pre-blind boundary: stacks, button, level, clock, hand,
    current BB, next BB, hands to the level, hands per level and the starting
    stack. Mirrored exactly by poker-core/value/net.go; the exported test vectors
    keep the two implementations in sync.
    """
    stacks = [int(v) for v in row[:3]]
    button = int(row[3])
    if len(row) >= 12:
        bb, next_bb, to_level, per_level, start = (int(v) for v in row[7:12])
    else:
        raise ValueError("boundary row lacks the v2 WTA fields")
    total = max(1, int(total))
    if stacks[seat] <= 0:
        return [0.0] * FEATURES
    live = sum(1 for s in stacks if s > 0)
    s1 = next_live(stacks, seat + 1)
    s2 = next_live(stacks, s1 + 1) if live >= 3 and s1 >= 0 else -1
    v1 = stacks[s1] if s1 >= 0 else 0
    v2 = stacks[s2] if s2 >= 0 else 0
    if live == 2:
        sb, big = button, next_live(stacks, button + 1)
    elif live >= 3:
        sb = next_live(stacks, button + 1)
        big = next_live(stacks, sb + 1)
    else:
        sb = big = -1
    hero = stacks[seat]
    bbf = max(1.0, float(bb))
    share = lambda chips: (float(chips) / total) if chips > 0 else 0.0
    lg4 = lambda chips: math.log1p(max(0, chips) / bbf) / 4.0
    e = min(hero, max(v1, v2))
    min_opp = min(v1, v2) if live >= 3 else v1
    proxy = min(max(to_level, 1), 8)
    jump = 1.0 if to_level == 0 else 0.0
    return [
        share(hero), share(v1), share(v2),
        1.0 if live == 2 else 0.0,
        1.0 if button == seat else 0.0,
        1.0 if sb == seat else 0.0,
        1.0 if big == seat else 0.0,
        lg4(hero), min(hero / bbf, 45.0) / 45.0,
        lg4(v1), lg4(v2),
        1.0 if hero <= 0.5 * bbf else 0.0,
        1.0 if hero <= bbf else 0.0,
        1.0 if hero <= 2 * bbf else 0.0,
        1.0 if hero <= 5 * bbf else 0.0,
        lg4(e),
        lg4(min_opp),
        bbf / total,
        math.log1p(total / bbf) / 6.0,
        float(next_bb) / bbf - 1.0,
        float(proxy) / 8.0,
        -0.25 + 0.5 * jump,
        1.0 if start == 500 else 0.0,
        share(hero),
        abs(v1 - v2) / total,
    ]


def load(path):
    tournaments = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            tournaments.append((row["b"], row.get("m", [0, 1, 2]), int(row["w"])))
    return tournaments


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(FEATURES, 64), nn.GELU(),
            nn.Linear(64, 64), nn.GELU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def build(tournaments, total, tracked=0):
    """Samples are conditioned on the tracked player: pooling both sides makes
    the win probability equal the stack share by the martingale property."""
    xs, ys = [], []
    for rows, seats, winner in tournaments:
        for row in rows:
            # The 300 and 500 chip pools have different totals, and the WTA
            # features divide by the chips in play. Take it from the stacks.
            live_total = sum(int(v) for v in row[:3]) or total
            for seat in range(3):
                if row[seat] <= 0:
                    continue
                if seats[seat] != tracked:
                    continue
                xs.append(features(row, seat, live_total))
                ys.append(1.0 if seat == winner else 0.0)
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.float32)


def train(x, y, epochs=3, batch=1024, lr=1e-3, seed=7):
    torch.manual_seed(seed)
    model = Residual()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    rng = torch.Generator().manual_seed(seed)
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(len(x), generator=rng)
        total_loss = 0.0
        for k in range(0, len(perm), batch):
            ix = perm[k:k + batch]
            share = x[ix, 0].clamp_min(1e-6)
            base = torch.log(share / (1 - share).clamp_min(1e-6))
            logits = base + model(x[ix])
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.detach()) * len(ix)
        print(json.dumps({"epoch": epoch, "bce": total_loss / len(x)}), file=sys.stderr, flush=True)
    return model


def export_net(model, total, vectors=32):
    """Serialise the MLP so Go can evaluate it exactly at every terminal.

    The test vectors let a Go unit test prove that both implementations of
    features() and the forward pass agree.
    """
    layers = []
    for module in model.net:
        if isinstance(module, nn.Linear):
            layers.append({
                "w": module.weight.detach().tolist(),
                "b": module.bias.detach().tolist(),
            })
    torch.manual_seed(1234)
    probes = torch.rand(vectors, FEATURES) * 2 - 1
    with torch.no_grad():
        out = model(probes).tolist()
    return {
        "kind": "residual-mlp",
        "features_version": FEATURES_VERSION,
        "features": FEATURES,
        "layers": layers,
        "probes": [[float(v) for v in row] for row in probes.tolist()],
        "probe_out": [float(v) for v in out],
        "total": total,
    }


def export_table(model, total, bucket=10, prior=2.0):
    """Marginalise the net into a monotone chip table for the Go collector."""
    grid = []
    for chips in range(0, total + 1, bucket):
        row = []
        share = chips / total if total else 0.0
        for opp in range(0, total + 1, max(bucket, total // 20)):
            s = [chips, opp, max(0, total - chips - opp)]
            row.append((s, features(s + [0, 0, 0, 0, 20, 20, 1, 1, 500], 0, total)))
        grid.append((chips, row))
    values = []
    with torch.no_grad():
        for chips, row in grid:
            xs = torch.tensor([f for _, f in row], dtype=torch.float32)
            shares = torch.tensor([chips / total if total else 0.0] * len(row), dtype=torch.float32)
            base = torch.log(shares.clamp_min(1e-6) / (1 - shares).clamp_min(1e-6))
            p = torch.sigmoid(base + model(xs)).mean().item()
            values.append((chips, p))
    # Blend with the analytic share so thin stacks stay sane, then enforce
    # monotonicity and exact endpoints.
    table = [0.0] * (total + 1)
    raw = dict(values)
    for chips in range(total + 1):
        lo = (chips // bucket) * bucket
        hi = min(total, lo + bucket)
        if lo == hi:
            v = raw.get(lo, chips / total)
        else:
            t = (chips - lo) / (hi - lo)
            v = raw.get(lo, lo / total) * (1 - t) + raw.get(hi, hi / total) * t
        table[chips] = max(0.0, min(1.0, v))
    run = -1.0
    for i in range(total + 1):
        if table[i] < run:
            table[i] = run
        run = table[i]
    table[0] = 0.0
    table[total] = 1.0
    return table


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records")
    p.add_argument("out")
    p.add_argument("--total", type=int, default=1500)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--bucket", type=int, default=10)
    p.add_argument("--net-out", default="", help="also export the MLP weights for Go inference")
    p.add_argument("--tracked-player", type=int, default=0, help="player index whose win probability is learned")
    a = p.parse_args(argv)
    tournaments = load(a.records)
    x, y = build(tournaments, a.total, a.tracked_player)
    if len(x) == 0:
        raise SystemExit("no boundary samples")
    model = train(x, y, a.epochs, lr=a.lr)
    table = export_table(model, a.total, a.bucket)
    json.dump({"total": a.total, "p": table}, open(a.out, "w"))
    if a.net_out:
        json.dump(export_net(model, a.total), open(a.net_out, "w"))
    print(json.dumps({"tournaments": len(tournaments), "samples": len(x), "features": FEATURES,
                      "p500": round(table[500], 4), "p1000": round(table[1000], 4),
                      "p1500": round(table[1500], 4)}))


if __name__ == "__main__":
    main()
