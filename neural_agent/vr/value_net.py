"""Scalar state value for PPO: P(win the tournament | state)."""
import torch
from torch import nn

from .hand_features import FEATURES, HandFeatures
from .networks_v3 import V3TableEncoder


class TournamentValue(nn.Module):
    def __init__(self, width: int = 256, blocks: int = 4, ffn: int = 688, nhead: int = 8):
        super().__init__()
        self.features = HandFeatures()
        self.feature_projection = nn.Linear(FEATURES, width, bias=False)
        nn.init.zeros_(self.feature_projection.weight)
        self.encoder = V3TableEncoder(width, blocks, ffn, nhead)
        self.head = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, cards, g, events, padding, legal):
        actor = torch.zeros(g.size(0), dtype=torch.long, device=g.device)
        context = self.feature_projection(self.features(cards).float())
        x = self.encoder(cards, g, events, padding, legal, actor, context)
        # The encoder returns one token per action slot; the state summary is
        # their mean, so the value does not depend on slot ordering.
        return self.head(x.mean(dim=1)).squeeze(-1)


def build_value() -> TournamentValue:
    return TournamentValue()
