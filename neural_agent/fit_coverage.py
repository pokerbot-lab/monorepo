"""Deterministic, coverage-aware selection of one disjoint plan for a whole fit."""
from array import array
from collections import defaultdict, deque
import hashlib
import math
import struct

import numpy as np

from .cancellation import ensure_active
from .proto import lab_pb2 as pb


# Public, versioned bins: the first two are the scheduling constraints.
AXES = (("format_street", 8), ("format_stack", 8), ("hand_band", 6), ("call_price", 4),
        ("pot_shape", 4), ("private_hand", 169), ("board_texture", 13))
STRAIGHT_WINDOWS = (*[31 << i for i in range(9)], (1 << 12) | 15)


def classify(obs):
    g, cards = obs.globals, obs.cards
    if len(g) != 32 or len(cards) != 7 or not 0 <= g[0] <= 3 or g[1] not in (2, 3) or g[2] < 1:
        raise ValueError("invalid public context for fit coverage")
    street, fmt, hand = g[0], g[1] - 2, g[2]
    bb, pot, call = max(1, g[7]), g[8], g[9]
    statuses, paid = g[19:28:4], g[17:26:4]
    # Include chips already committed on this street: an opponent who just
    # jammed still has a stack for this decision even with nothing behind.
    opp = max((g[16 + i*4] + g[18 + i*4] for i in (1, 2) if statuses[i] >= 2), default=0)
    eff = min(g[16] + g[18], opp)
    stack = 0 if eff <= 5*bb else 1 if eff <= 10*bb else 2 if eff <= 20*bb else 3
    band = sum(hand > limit for limit in (1, 6, 10, 15, 20))
    price = 0 if not call else 1 if 5*call <= pot+call else 2 if 3*call <= pot+call else 3
    side = any(status == 2 and cap > 0 and sum(k >= 2 and p > cap for k, p in zip(statuses, paid)) >= 2
               for status, cap in zip(statuses, paid))
    shape = 3 if side else 2 if 2 in statuses else 1 if all(k >= 2 for k in statuses) else 0

    n = (0, 3, 4, 5)[street]
    visible = cards[:2+n]
    if any(not 1 <= c <= 52 for c in visible) or any(cards[2+n:]):
        raise ValueError("invalid visible cards for fit coverage")
    a, b = sorted(((cards[0]-1) % 13, (cards[1]-1) % 13))
    suited = (cards[0]-1) // 13 == (cards[1]-1) // 13
    hole = 13*a+b if suited else 13*b+a
    texture = 0
    if street:
        ranks = {(c-1) % 13 for c in visible[2:]}
        suits = [0] * 4
        for c in visible[2:]:
            suits[(c-1)//13] += 1
        mask = sum(1 << rank for rank in ranks)
        connected = any((mask & window).bit_count() >= 3 for window in STRAIGHT_WINDOWS)
        texture = 1 + 6*(len(ranks) < n) + 2*(min(max(suits), 3)-1) + connected
        # The canonical cards contain only this hero and the revealed board.
        card_key = ((4*fmt+street) << 42) | sum(c << (6*i) for i, c in enumerate(visible))
    else:
        position = 0 if not g[12] else 1 if not g[13] else 2 if not g[14] else 3
        # AKs alone is not a redundant opening. Include public context.
        card_key = -1 - ((((4*fmt+position)*4+stack)*169) + hole)
    return (4*fmt+street, 4*fmt+stack, band, price, shape, hole, texture), card_key


def target_counts(available, size):
    counts = available.tolist()
    total = sum(counts)
    smooth = [math.sqrt(n) for n in counts]
    scale = sum(smooth)
    return [min(n, math.ceil(size*(.75*n/total + .25*s/scale))) for n, s in zip(counts, smooth)]


class FitCoverageReplay:
    def __init__(self, rows, rng, steps, batch_size, cancel=None):
        size = steps * 2 * batch_size
        order = list(range(len(rows)))
        rng.shuffle(order)
        observations = set()
        row_ids, cards = array("I"), array("q")
        groups = np.empty((len(rows), len(AXES)), dtype=np.uint8)
        for i, row in enumerate(order):
            if i % 2048 == 0:
                ensure_active(cancel)
            raw = rows[row][0]
            if raw in observations:
                continue
            observations.add(raw)
            axes, key = classify(pb.Observation.FromString(raw))
            groups[len(row_ids)] = axes
            cards.append(key)
            row_ids.append(row)
        unique = len(row_ids)
        if unique < size:
            raise ValueError(f"fit coverage needs {size} distinct observations; the reservoir only has {unique}")
        del observations, order
        groups = groups[:unique]
        available = [np.bincount(groups[:, i], minlength=n) for i, (_, n) in enumerate(AXES)]
        goals = [target_counts(x, size) for x in available]
        picked = [[0] * n for _, n in AXES]
        used = bytearray(unique)
        natural = deque(range(unique))
        signatures, contexts = defaultdict(int), defaultdict(int)
        chosen = []

        def take(q, limit):
            options = []
            while q and len(options) < limit:
                item = q.popleft()
                if not used[item]:
                    options.append(item)
            return options

        def fatigue(i):
            key, price = cards[i], int(groups[i, 3])
            # Repeat cards and same-price siblings get a soft penalty,
            # not a cap: a different betting decision can still be useful.
            by_card = math.log1p(signatures.get(key, 0))
            by_context = math.log1p(contexts.get((key, price), 0))
            return (.45 if key >= 0 else .18)*by_card + (.35 if key >= 0 else .13)*by_context

        def choose(i):
            assert not used[i]
            used[i] = 1
            chosen.append(i)
            for dimension, bucket in enumerate(groups[i]):
                picked[dimension][bucket] += 1
            key, price = cards[i], int(groups[i, 3])
            signatures[key] += 1
            contexts[key, price] += 1

        def take_natural():
            options = take(natural, 8)
            _, best = min((fatigue(i) + .18*k, i) for k, i in enumerate(options))
            natural.extendleft(reversed([i for i in options if i != best]))
            choose(best)

        reserve = size // 4
        for i in range(size - reserve):
            if i % 256 == 0:
                ensure_active(cancel)
            take_natural()

        queues = [[deque() for _ in range(AXES[d][1])] for d in range(2)]
        for i, (a, b) in enumerate(groups[:, :2]):
            if i % 2048 == 0:
                ensure_active(cancel)
            if not used[i]:
                queues[0][a].append(i)
                queues[1][b].append(i)

        def gap(d, bucket):
            goal, used_count = goals[d][bucket], picked[d][bucket]
            return max(0, goal-used_count) / max(1, goal)

        priority_rows = 0
        for i in range(reserve):
            if i % 256 == 0:
                ensure_active(cancel)
            candidates = []
            for d in range(2):
                ranked = sorted(range(AXES[d][1]), key=lambda k: (-gap(d, k), k))
                for k in ranked:
                    if not gap(d, k):
                        break
                    q = queues[d][k]
                    opts = take(q, 12)
                    if opts:
                        candidates.append((q, opts))
                        break
            if not candidates:
                take_natural()
                continue
            flat = {k for _, opts in candidates for k in opts}

            def gain(k):
                g = groups[k]
                return (sum(gap(d, g[d]) for d in range(2))
                        + .16*sum(gap(d, g[d]) for d in range(2, len(AXES)))
                        - .26*fatigue(k))

            best = min(flat, key=lambda k: (-gain(k), k))
            for q, opts in candidates:
                q.extendleft(reversed([k for k in opts if k != best]))
            choose(best)
            priority_rows += 1

        # Stripe each format/street and replay age over the optimizer steps,
        # then shuffle within each batch. Match the chosen order on resume.
        stripes = defaultdict(list)
        for i in chosen:
            row = rows[row_ids[i]]
            stripes[(int(groups[i, 0]), row[2])].append(row)
        batches = [[] for _ in range(steps)]
        slot = 0
        for band in sorted(stripes):
            values = stripes[band]
            rng.shuffle(values)
            for row in values:
                batches[slot % steps].append(row)
                slot += 1
        sha = hashlib.sha256()
        self.batches = []
        for batch in batches:
            ensure_active(cancel)
            assert len(batch) == 2*batch_size
            rng.shuffle(batch)
            for raw, target, iteration in batch:
                sha.update(struct.pack("<II6f", len(raw), iteration, *target))
                sha.update(raw)
            self.batches.append((batch[:batch_size], batch[batch_size:]))

        self.receipt = pb.FitCoverageReplay(unique_pool=unique, sampled_rows=size, priority_rows=priority_rows,
                                           selection_sha256=sha.hexdigest(),
                                           postflop_card_pool=len({key for key in cards if key >= 0}),
                                           postflop_card_sampled=sum(key >= 0 for key in signatures))
        for d, (name, _) in enumerate(AXES):
            self.receipt.axes.add(name=name, available=available[d].tolist(), sampled=picked[d],
                                  goal=goals[d] if d < 2 else [])
