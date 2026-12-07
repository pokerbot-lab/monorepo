import math
from typing import Optional

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from .hand_features import HandFeatures, FEATURES


def hu_call_fraction(g: torch.Tensor, seats: torch.Tensor, actor: torch.Tensor,
                     add: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    """Only slot 1 changes, at a two-seat terminal response to an all-in."""
    paid = seats[:, :, 1]
    allin = seats[:, :, 3] == 2
    own = paid.gather(1, actor[:, None])
    excess = ((paid * allin).sum(1, keepdim=True) - own - add[:, 1:2]).clamp_min(0)
    hu = ((g[:, 1] == 2) & (seats[:, :, 3] == 0).any(1) & allin.any(1)
          & legal[:, 0] & legal[:, 1] & ~legal[:, 2:].any(1))
    pot = g[:, 8:9] + add
    denom = torch.cat((pot[:, :1], pot[:, 1:2] - excess * hu[:, None], pot[:, 2:]), dim=1)
    return add / denom.clamp_min(1)


def canonical_hu_actor(g: torch.Tensor, events: torch.Tensor):
    """Actor remains at 0. Put the live opponent at 1 in inherited HU only."""
    swap = (g[:, 1] == 2) & (g[:, 23] == 0) & (g[:, 27] != 0)
    flip_pos = torch.remainder(-g[:, 12:15], 3)
    new_g = torch.cat((g[:, :12], flip_pos, g[:, 15:20], g[:, 24:28], g[:, 20:24], g[:, 28:]), 1)
    seat = torch.where(swap[:, None], torch.remainder(-events[:, :, 0], 3), events[:, :, 0])
    return torch.where(swap[:, None], new_g, g), torch.cat((seat.unsqueeze(2), events[:, :, 1:]), 2)


class TableEncoder(nn.Module):
    """Public betting history, one private hand, and actor-aware action sizes."""

    def __init__(self, width, blocks, ffn):
        super().__init__()
        self.width = width
        self.effective_hu_price = False
        self.recompute_long_attention = False
        self.card_id = nn.Embedding(53, width, padding_idx=0)
        self.rank = nn.Embedding(14, width, padding_idx=0)
        self.suit = nn.Embedding(5, width, padding_idx=0)
        self.card_role = nn.Embedding(4, width)
        self.seat = nn.Embedding(3, width)
        self.event_kind = nn.Embedding(3, width)
        self.event_street = nn.Embedding(4, width)
        self.event_amount = nn.Sequential(nn.Linear(3, width), nn.GELU(), nn.Linear(width, width))
        self.table = nn.Sequential(nn.Linear(41, width), nn.GELU(), nn.Linear(width, width))
        self.slot = nn.Embedding(6, width)
        self.action = nn.Sequential(nn.Linear(6, width), nn.GELU(), nn.Linear(width, width))
        self.register_buffer("card_roles", torch.tensor([0, 0, 1, 1, 1, 2, 3]), persistent=False)
        self.register_buffer("chip_fields", torch.tensor([8, 9, 10, 11, 16, 20, 24, 28, 29]), persistent=False)
        self.register_buffer("frequencies", torch.exp(
            torch.arange(0, width, 2, dtype=torch.float32) * (-math.log(10000) / width)
        ), persistent=False)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                width, width // 32, ffn, dropout=0.0, activation="gelu",
                batch_first=True, norm_first=True,
            ), blocks, norm=nn.LayerNorm(width), enable_nested_tensor=False,
        )
        for layer in self.encoder.layers:
            for parameter in layer.parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)

    def forward(self, cards: torch.Tensor, g: torch.Tensor, events: torch.Tensor,
                padding: torch.Tensor, legal: torch.Tensor, actor: torch.Tensor,
                context: Optional[torch.Tensor] = None) -> torch.Tensor:
        missing = cards == 0
        ranks = ((cards - 1) % 13 + 1).masked_fill(missing, 0)
        suits = ((cards - 1) // 13 + 1).masked_fill(missing, 0)
        card_tokens = self.card_id(cards) + self.rank(ranks) + self.suit(suits) + self.card_role(self.card_roles)
        bb = g[:, 7:8].clamp_min(1)
        total = g[:, 15:16].clamp_min(1)
        extra_chips = torch.log1p(torch.index_select(g, 1, self.chip_fields) / bb)
        table_token = self.table(torch.cat((torch.log1p(g) / 5, extra_chips), dim=1)) + self.seat(actor)
        if context is not None:
            table_token = table_token + context

        # The critic's globals are ordered from the beneficiary's viewpoint,
        # but the action size and stack-to-call always belong to the actor.
        seats = g[:, 16:28].reshape(-1, 3, 4)
        actor_seat = seats.gather(1, actor.reshape(-1, 1, 1).expand(-1, 1, 4)).squeeze(1)
        stack, paid = actor_seat[:, :1], actor_seat[:, 2:3]
        zero = torch.zeros_like(stack)
        to = torch.cat((zero, zero, g[:, 28:32]), dim=1).masked_fill(~legal, 0)
        add = torch.cat((zero, g[:, 9:10], (g[:, 28:32] - paid).clamp_min(0)), dim=1).masked_fill(~legal, 0)
        fraction = (hu_call_fraction(g, seats, actor, add, legal) if self.effective_hu_price
                    else add / (g[:, 8:9] + add).clamp_min(1))
        features = torch.stack((
            torch.log1p(add / bb), torch.log1p(to / bb), fraction,
            add / total, (stack - add).clamp_min(0) / total, legal.to(g.dtype),
        ), dim=-1)
        action_tokens = self.action(features) + self.slot(torch.arange(6, device=g.device))

        positions = torch.arange(events.shape[1], dtype=torch.float32, device=g.device)[:, None] * self.frequencies
        positions = torch.stack((torch.sin(positions), torch.cos(positions)), dim=-1).flatten(1)
        history = (self.seat(events[:, :, 0]) + self.event_kind(events[:, :, 1])
                   + self.event_street(events[:, :, 2]) + self.event_amount(torch.log1p(events[:, :, 3:].float() / bb[:, None]))
                   + positions)
        tokens = torch.cat((table_token[:, None], action_tokens, card_tokens, history), dim=1)
        first = torch.zeros((g.shape[0], 1), dtype=torch.bool, device=g.device)
        mask = torch.cat((first, ~legal, missing, padding), dim=1)
        if torch.jit.is_scripting():
            encoded = self.encoder(tokens, src_key_padding_mask=mask)
        elif self.recompute_long_attention and self.training and events.shape[1] > 48:
            # Keep the physical microbatch intact on long histories by
            # recomputing each Transformer block during backward.
            encoded = self._recompute(tokens, mask)
        else:
            encoded = self.encoder(tokens, src_key_padding_mask=mask)
        return encoded[:, 1:7] + encoded[:, :1]

    @torch.jit.unused
    def _recompute(self, tokens, mask):
        for layer in self.encoder.layers:
            tokens = checkpoint(layer, tokens, src_key_padding_mask=mask, use_reentrant=False)
        return self.encoder.norm(tokens)

class ActionHead(nn.Module):
    def __init__(self, width, blocks, ffn):
        super().__init__()
        self.encoder = TableEncoder(width, blocks, ffn)
        self.head = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))
        # R0/r0 and the untrained baseline have exactly zero outputs.
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def values(self, cards: torch.Tensor, g: torch.Tensor, events: torch.Tensor,
               padding: torch.Tensor, legal: torch.Tensor, actor: torch.Tensor) -> torch.Tensor:
        x = self.encoder(cards, g, events, padding, legal, actor)
        return self.head(x).squeeze(-1).float().masked_fill(~legal, 0)


class DecisionHead(ActionHead):
    """R and r only accept the actor's public-plus-own-cards view."""

    def forward(self, cards: torch.Tensor, g: torch.Tensor, events: torch.Tensor,
                padding: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        actor = torch.zeros(g.shape[0], dtype=torch.long, device=g.device)
        return self.values(cards, g, events, padding, legal, actor)


class FeatureDecisionHead(ActionHead):
    def __init__(self, width, blocks, ffn):
        super().__init__(width, blocks, ffn)
        self.canonical_hu = False
        self.features = HandFeatures()
        self.feature_projection = nn.Linear(FEATURES, width, bias=False)
        nn.init.zeros_(self.feature_projection.weight)

    def forward(self, cards: torch.Tensor, g: torch.Tensor, events: torch.Tensor,
                padding: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        return self.feature_logits(cards, g, events, padding, legal, self.features(cards))

    def feature_logits(self, cards: torch.Tensor, g: torch.Tensor, events: torch.Tensor,
                       padding: torch.Tensor, legal: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        if self.canonical_hu:
            g, events = canonical_hu_actor(g, events)
        actor = torch.zeros(g.size(0), dtype=torch.long, device=g.device)
        context = self.feature_projection(features.float())
        x = self.encoder(cards, g, events, padding, legal, actor, context)
        return self.head(x).squeeze(-1).float().masked_fill(~legal, 0)


class FeaturePolicyHead(FeatureDecisionHead):
    def forward(self, cards: torch.Tensor, g: torch.Tensor, events: torch.Tensor,
                padding: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        logits = self.feature_logits(cards, g, events, padding, legal, self.features(cards))
        return logits.masked_fill(~legal, -torch.inf).softmax(-1)


class CriticHead(ActionHead):
    """Q accepts the beneficiary's view and the explicit relative actor."""

    def forward(self, cards: torch.Tensor, g: torch.Tensor, events: torch.Tensor,
                padding: torch.Tensor, legal: torch.Tensor, relative_actor: torch.Tensor) -> torch.Tensor:
        return self.values(cards, g, events, padding, legal, relative_actor)


class LeagueCriticHead(ActionHead):
    """Same beneficiary value, conditioned on an ordered, private-to-training roster."""

    def __init__(self, width, blocks, ffn):
        super().__init__(width, blocks, ffn)
        self.identities = nn.Embedding(6, width, padding_idx=0)
        self.roster_projection = nn.Linear(3 * width, width)
        nn.init.zeros_(self.roster_projection.weight)
        nn.init.zeros_(self.roster_projection.bias)

    def forward(self, cards, g, events, padding, legal, relative_actor, lineup):
        ids = torch.stack((lineup & 7, (lineup >> 3) & 7, (lineup >> 6) & 7), dim=1)
        context = self.roster_projection(self.identities(ids).flatten(1))
        x = self.encoder(cards, g, events, padding, legal, relative_actor, context)
        return self.head(x).squeeze(-1).float().masked_fill(~legal, 0)


def build_head(role, width, blocks, ffn, min_parameters, max_parameters, lineup=False, hand_features=False):
    if role not in ("R", "r", "Q", "Pi") or width < 32 or width % 32 or min(blocks, ffn, min_parameters) <= 0:
        raise ValueError("invalid VR model role or dimensions")
    if lineup and role != "Q":
        raise ValueError("only the critic may see policy identities")
    if hand_features and role == "Q" or role == "Pi" and not hand_features:
        raise ValueError("invalid actor feature contract")
    net = (FeaturePolicyHead if role == "Pi" else FeatureDecisionHead if hand_features else
           LeagueCriticHead if lineup else CriticHead if role == "Q" else DecisionHead)(width, blocks, ffn)
    count = sum(p.numel() for p in net.parameters())
    if not min_parameters <= count <= max_parameters:
        raise ValueError(f"{role} has {count} parameters; expected [{min_parameters}, {max_parameters}]")
    return net, count
