"""V3 policy: wider Pre-LN transformer with gated SwiGLU feed-forward blocks."""
import math
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

from .hand_features import FEATURES, HandFeatures
from .networks import canonical_hu_actor


class SwiGLU(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(width, hidden)
        self.value = nn.Linear(width, hidden)
        self.out = nn.Linear(hidden, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(F.silu(self.gate(x)) * self.value(x))


class V3EncoderLayer(nn.Module):
    """Pre-LN self-attention followed by a gated SwiGLU block."""

    def __init__(self, width: int, nhead: int, ffn: int, dropout: float = 0.0):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(width, nhead, dropout=dropout, batch_first=True)
        self.ffn = SwiGLU(width, ffn)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor, src_key_padding_mask: torch.Tensor) -> torch.Tensor:
        x = self.norm1(src)
        x, _ = self.self_attn(x, x, x, key_padding_mask=src_key_padding_mask, need_weights=False)
        src = src + self.dropout1(x)
        x = self.norm2(src)
        src = src + self.dropout2(self.ffn(x))
        return src


class V3EncoderStack(nn.Module):
    def __init__(self, width: int, blocks: int, ffn: int, nhead: int, dropout: float = 0.0):
        super().__init__()
        self.layers = nn.ModuleList([V3EncoderLayer(width, nhead, ffn, dropout) for _ in range(blocks)])
        self.norm = nn.LayerNorm(width)

    def forward(self, tokens: torch.Tensor, src_key_padding_mask: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            tokens = layer(tokens, src_key_padding_mask)
        return self.norm(tokens)


# Appended to the table token, so the first Linear can be widened in place:
# every pre-existing column keeps its weight, the new ones start at zero.
DERIVED_GLOBALS = 13
DERIVED_PER_SEAT = 8
DERIVED = DERIVED_GLOBALS + 3 * DERIVED_PER_SEAT


def derived_features(g: torch.Tensor) -> torch.Tensor:
    """Ratios the raw integer globals only imply implicitly.

    The opponent behind the reference V9/V10 encoder receives log-per-BB and
    fraction-of-total chips, pot odds, per-seat stack/pot and explicit position
    and participation flags. A linear layer cannot divide, so a small card
    network has to relearn these ratios from scratch. They are appended to the
    table token only; the wire Observation stays obs-v2 and every existing
    checkpoint keeps consuming the same 32 globals.
    """
    bb = g[:, 7:8].clamp_min(1)
    total = g[:, 15:16].clamp_min(1)
    pot = g[:, 8:9]
    price = g[:, 9:10]
    incr = g[:, 11:12]
    left = g[:, 4:5].clamp_min(0)
    glob = torch.cat((
        (g[:, 1:2] == 2).to(g.dtype),
        torch.log1p(pot / bb) / 5,
        torch.log1p(price / bb) / 5,
        torch.log1p(incr / bb) / 5,
        pot / total,
        bb / total,
        torch.log1p(total / bb) / 5,
        price / (pot + price).clamp_min(1),
        torch.log1p(left) / 5,
        (left == 0).to(g.dtype),
        g[:, 0:1] / 3,
        g[:, 2:3].clamp_max(500) / 500,
        g[:, 3:4].clamp_max(16) / 16,
    ), dim=1)
    seats = g[:, 16:28].reshape(-1, 3, 4)
    blocks = [glob]
    for j in range(3):
        s = seats[:, j, :]
        stack, paid, street, status = s[:, 0:1], s[:, 1:2], s[:, 2:3], s[:, 3:4]
        blocks.append(torch.cat((
            stack / total,
            torch.log1p(stack / bb) / 5,
            torch.log1p(paid / bb) / 5,
            torch.log1p(street / bb) / 5,
            torch.log1p(stack / pot.clamp_min(1)) / 5,
            torch.log1p((stack + paid) / bb) / 5,
            (status >= 2).to(g.dtype),
            (status == 3).to(g.dtype),
        ), dim=1))
    return torch.cat(blocks, dim=1)


class V3TableEncoder(nn.Module):
    """Same token contract as TableEncoder, wider and with SwiGLU blocks."""

    def __init__(self, width: int = 256, blocks: int = 4, ffn: int = 688, nhead: int = 8,
                 derived: bool = False):
        super().__init__()
        self.width = width
        self.derived = derived
        self.card_id = nn.Embedding(53, width, padding_idx=0)
        self.rank = nn.Embedding(14, width, padding_idx=0)
        self.suit = nn.Embedding(5, width, padding_idx=0)
        self.card_role = nn.Embedding(4, width)
        self.seat = nn.Embedding(3, width)
        self.event_kind = nn.Embedding(3, width)
        self.event_street = nn.Embedding(4, width)
        self.event_amount = nn.Sequential(nn.Linear(3, width), nn.GELU(), nn.Linear(width, width))
        self.table = nn.Sequential(nn.Linear(41 + (DERIVED if derived else 0), width), nn.GELU(), nn.Linear(width, width))
        self.slot = nn.Embedding(6, width)
        self.action = nn.Sequential(nn.Linear(8 if derived else 6, width), nn.GELU(), nn.Linear(width, width))
        self.register_buffer("card_roles", torch.tensor([0, 0, 1, 1, 1, 2, 3]), persistent=False)
        self.register_buffer("chip_fields", torch.tensor([8, 9, 10, 11, 16, 20, 24, 28, 29]), persistent=False)
        self.register_buffer("frequencies", torch.exp(
            torch.arange(0, width, 2, dtype=torch.float32) * (-math.log(10000) / width)
        ), persistent=False)
        self.encoder = V3EncoderStack(width, blocks, ffn, nhead)
        for layer in self.encoder.layers:
            for parameter in layer.parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)

    def forward(self, cards: torch.Tensor, g: torch.Tensor, events: torch.Tensor,
                padding: torch.Tensor, legal: torch.Tensor, actor: torch.Tensor,
                context: torch.Tensor) -> torch.Tensor:
        missing = cards == 0
        ranks = ((cards - 1) % 13 + 1).masked_fill(missing, 0)
        suits = ((cards - 1) // 13 + 1).masked_fill(missing, 0)
        card_tokens = self.card_id(cards) + self.rank(ranks) + self.suit(suits) + self.card_role(self.card_roles)
        bb = g[:, 7:8].clamp_min(1)
        total = g[:, 15:16].clamp_min(1)
        extra_chips = torch.log1p(torch.index_select(g, 1, self.chip_fields) / bb)
        table_input = torch.cat((torch.log1p(g[:, :32]) / 5, extra_chips), dim=1)
        if self.derived:
            table_input = torch.cat((table_input, derived_features(g)), dim=1)
        table_token = self.table(table_input) + self.seat(actor) + context

        seats = g[:, 16:28].reshape(-1, 3, 4)
        actor_seat = seats.gather(1, actor.reshape(-1, 1, 1).expand(-1, 1, 4)).squeeze(1)
        stack, paid = actor_seat[:, :1], actor_seat[:, 2:3]
        zero = torch.zeros_like(stack)
        to = torch.cat((zero, zero, g[:, 28:]), dim=1).masked_fill(~legal, 0)
        add = torch.cat((zero, g[:, 9:10], (g[:, 28:] - paid).clamp_min(0)), dim=1).masked_fill(~legal, 0)
        fraction = add / (g[:, 8:9] + add).clamp_min(1)
        if self.derived:
            # The reference action token also carries the pot fraction of the
            # amount added and an all-in flag; the bet-to-pot-before ratio is
            # not the same as our pot-odds fraction above.
            extra = torch.stack((
                add / g[:, 8:9].clamp_min(1),
                (add >= stack).to(g.dtype),
            ), dim=-1)
            features = torch.cat((torch.stack((
                torch.log1p(add / bb), torch.log1p(to / bb), fraction,
                add / total, (stack - add).clamp_min(0) / total, legal.to(g.dtype),
            ), dim=-1), extra), dim=-1)
        else:
            features = torch.stack((
                torch.log1p(add / bb), torch.log1p(to / bb), fraction,
                add / total, (stack - add).clamp_min(0) / total, legal.to(g.dtype),
            ), dim=-1)
        action_tokens = self.action(features) + self.slot(torch.arange(legal.size(1), device=g.device))

        positions = torch.arange(events.shape[1], dtype=torch.float32, device=g.device)[:, None] * self.frequencies
        positions = torch.stack((torch.sin(positions), torch.cos(positions)), dim=-1).flatten(1)
        history = (self.seat(events[:, :, 0]) + self.event_kind(events[:, :, 1])
                   + self.event_street(events[:, :, 2]) + self.event_amount(torch.log1p(events[:, :, 3:].float() / bb[:, None]))
                   + positions)
        tokens = torch.cat((table_token[:, None], action_tokens, card_tokens, history), dim=1)
        first = torch.zeros((g.shape[0], 1), dtype=torch.bool, device=g.device)
        # Extra sizes query the entire original context but do not perturb
        # legacy keys/values. Their amounts are encoded in the query tokens.
        keys = torch.cat((legal[:, :6], torch.zeros_like(legal[:, 6:])), dim=1)
        mask = torch.cat((first, ~keys, missing, padding), dim=1)
        encoded = self.encoder(tokens, mask)
        return encoded[:, 1:1+legal.size(1)] + encoded[:, :1]


class V3FeaturePolicyHead(nn.Module):
    def __init__(self, width: int = 256, blocks: int = 4, ffn: int = 688, nhead: int = 8,
                 derived: bool = False):
        super().__init__()
        self.canonical_hu = False
        self.derived = derived
        self.features = HandFeatures()
        self.feature_projection = nn.Linear(FEATURES, width, bias=False)
        nn.init.zeros_(self.feature_projection.weight)
        self.encoder = V3TableEncoder(width, blocks, ffn, nhead, derived)
        self.head = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def feature_logits(self, cards: torch.Tensor, g: torch.Tensor, events: torch.Tensor,
                       padding: torch.Tensor, legal: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        if self.canonical_hu:
            g, events = canonical_hu_actor(g, events)
        actor = torch.zeros(g.size(0), dtype=torch.long, device=g.device)
        context = self.feature_projection(features.float())
        x = self.encoder(cards, g, events, padding, legal, actor, context)
        return self.head(x).squeeze(-1).float().masked_fill(~legal, 0)

    def forward(self, cards: torch.Tensor, g: torch.Tensor, events: torch.Tensor,
                padding: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        logits = self.feature_logits(cards, g, events, padding, legal, self.features(cards))
        return logits.masked_fill(~legal, -torch.inf).softmax(-1)


def build_v3_policy(derived: bool = False, blocks: int = 4) -> V3FeaturePolicyHead:
    return V3FeaturePolicyHead(width=256, blocks=blocks, ffn=688, nhead=8, derived=derived)
