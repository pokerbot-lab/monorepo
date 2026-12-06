"""hand_features_v1: exact made hand and public texture, actor-visible cards only."""
from functools import lru_cache
from itertools import combinations_with_replacement
from math import comb

import numpy as np
import torch
from torch import nn


FEATURES = 34  # twice (valid, 9-way category, 5 ordered ranks), four texture bytes


@lru_cache(maxsize=1)
def _tables():
    # Rank multiset, including zero padding: sum C(sorted_rank[i]+i, i+1)
    # is the dense combinadic index. Suits only affect flush/straight flush.
    ranks = np.array(list(combinations_with_replacement(range(14), 7)), dtype=np.int16)
    choose = np.array([[comb(k+i, i+1) for k in range(14)] for i in range(7)])
    key = choose[np.arange(7), ranks].sum(1)
    counts = (ranks[:, :, None] == np.arange(1, 14)).sum(1)
    masks = np.arange(8192)
    bits = 1 << np.arange(13)
    distinct = (masks[:, None] & bits) != 0
    windows = np.array([4111] + [31 << k for k in range(9)])
    occ = np.stack([distinct[:, (w & bits) != 0].sum(1) for w in windows], 1)
    straight = ((occ == 5) * np.arange(4, 14)).max(1)
    top = np.sort(distinct * np.arange(1, 14), axis=1)[:, ::-1][:, :5]
    sr = np.zeros((8192, 7), np.uint8)
    sr[:, 0], sr[:, 1:6], sr[:, 6] = 5, top, distinct.sum(1)
    sf = straight > 0
    sr[sf, 0], sr[sf, 1], sr[sf, 2:6] = 8, straight[sf], 0

    present, pairs, trips, quads = [(counts >= n) @ bits for n in (1, 2, 3, 4)]
    raw = np.zeros((len(key), 10), np.uint8)
    raw[:, 1:6] = top[present]
    def assign(which, cat, leaders, remaining):
        prefix = np.column_stack(leaders) if leaders else np.empty((len(key), 0))
        ordered = np.column_stack((prefix, remaining))[:, :5]
        raw[which, 0], raw[which, 1:6] = cat, ordered[which]
    one, two = top[pairs][:, 0], top[pairs][:, 1]
    three, four = top[trips][:, 0], top[quads][:, 0]
    def omit(mask, rank):
        return mask & ~(1 << np.maximum(rank-1, 0))
    assign(one > 0, 1, [one], top[omit(present, one)] * [1, 1, 1, 0, 0])
    assign(two > 0, 2, [one, two], top[omit(omit(present, one), two)] * [1, 0, 0, 0, 0])
    assign(three > 0, 3, [three], top[omit(present, three)] * [1, 1, 0, 0, 0])
    assign(straight[present] > 0, 4, [straight[present]], top[present]*0)
    other = top[omit(pairs, three)][:, 0]
    assign((three > 0) & (other > 0), 6, [three, other], top[present]*0)
    assign(four > 0, 7, [four], top[omit(present, four)] * [1, 0, 0, 0, 0])
    raw[:, 6] = counts.sum(1) >= 5
    raw[:, 7], raw[:, 8], raw[:, 9] = counts.max(1), (counts >= 2).sum(1), occ[present].max(1)
    table = np.empty_like(raw)
    table[key] = raw
    return tuple(torch.from_numpy(a.copy()) for a in (choose, table, sr))


class HandFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        for name, value in zip(("choose", "rank_table", "suit_table"), _tables()):
            self.register_buffer(name, value, persistent=False)
        self.register_buffer("slots", torch.arange(7), persistent=False)
        self.register_buffer("shifts", torch.arange(4)*13, persistent=False)
        self.register_buffer("categories", torch.arange(9), persistent=False)

    def forward(self, cards: torch.Tensor) -> torch.Tensor:
        both = torch.cat((cards, torch.cat((torch.zeros_like(cards[:, :2]), cards[:, 2:]), 1)), 0)
        ranks = torch.where(both > 0, (both-1) % 13 + 1, 0).sort(1)[0]
        key = self.choose[self.slots, ranks].sum(1)
        r = self.rank_table[key]
        packed = torch.where(both > 0, torch.ones_like(both) << (both-1).clamp_min(0), 0).sum(1)
        suits = self.suit_table[(packed[:, None] >> self.shifts) & 8191]
        count, suit = suits[:, :, 6].max(1)
        f = suits[torch.arange(suit.size(0), device=suit.device), suit]
        best = torch.where(((count >= 5) & (f[:, 0] > r[:, 0]))[:, None], f[:, :6], r[:, :6])
        valid = r[:, 6:7]
        made = torch.cat((valid, best[:, :1] == self.categories, best[:, 1:6]), 1) * valid
        n = cards.size(0)
        return torch.cat((made[:n], made[n:], count[n:, None], r[n:, 7:10]), 1)
