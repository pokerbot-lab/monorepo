"""Advantage critic for Hawk: the V3 encoder with a per-action value head.

The critic shares the V3 policy's token layout and head shape, so it can warm
start from an existing policy checkpoint. Its head predicts the centered
advantage of every action slot instead of a policy logit.
"""
import torch
from torch import nn

from .networks_v3 import V3FeaturePolicyHead


class AdvantageCritic(V3FeaturePolicyHead):
    """Unnormalized advantage per action slot, masked to the legal grid."""

    def forward(self, cards: torch.Tensor, g: torch.Tensor, events: torch.Tensor,
                padding: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        return self.feature_logits(cards, g, events, padding, legal, self.features(cards))


def build_critic() -> AdvantageCritic:
    return AdvantageCritic(width=256, blocks=4, ffn=688, nhead=8)
