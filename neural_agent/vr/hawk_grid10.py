"""Migrate an eight-block Hawk to grid-v2 without changing its action families."""
import argparse
import math
from pathlib import Path

import torch
from torch import nn

from .networks_v3 import V3FeaturePolicyHead


class Grid10Policy(V3FeaturePolicyHead):
    def __init__(self, ffn=688):
        super().__init__(derived=True, blocks=8, ffn=ffn)
        self.grid10 = True
        self.encoder.slot = nn.Embedding(10, 256)
        self.split = nn.Linear(256, 1)
        nn.init.zeros_(self.split.weight)
        nn.init.constant_(self.split.bias, math.log(.05/.95))

    def forward(self, cards: torch.Tensor, g: torch.Tensor, events: torch.Tensor,
                padding: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        if g.size(1) != 36 or legal.size(1) != 10:
            raise ValueError("grid-v2 requires 36 globals and 10 action slots")
        actor = torch.zeros(g.size(0), dtype=torch.long, device=g.device)
        context = self.feature_projection(self.features(cards).float())
        x = self.encoder(cards, g, events, padding, legal, actor, context)
        logits = self.head(x).squeeze(-1).float().masked_fill(~legal, -torch.inf)
        old = logits[:, :6].softmax(-1)
        # Split only the non-shove raise mass, never fold, call or all-in.
        # A finite dummy row avoids NaN gradients when all new slots are masked.
        available = legal[:, 6:].any(1, keepdim=True)
        extra = logits[:, 6:].masked_fill(~available, 0.).softmax(-1)
        share = self.split(x[:, 1]).float().sigmoid() * available
        raises = old[:, 2:5]
        return torch.cat((old[:, :2], raises*(1-share), old[:, 5:6],
                          extra*share*raises.sum(1, keepdim=True)), dim=1)


@torch.no_grad()
def widen(model):
    wide = Grid10Policy(ffn=800)
    state = dict(wide.named_parameters())
    old = dict(model.named_parameters())
    if old.keys() != state.keys():
        raise ValueError("expected Grid10 weights")
    for key, dst in state.items():
        src = old[key]
        if key.endswith(".ffn.out.weight"):
            dst.zero_()
            dst = dst[:, :688]
        elif ".ffn.gate." in key or ".ffn.value." in key:
            dst = dst[:688]
        if dst.shape != src.shape:
            raise ValueError(f"unexpected shape: {key}")
        dst.copy_(src)
    return wide.eval()


def migrate(model):
    if model.canonical_hu or not model.derived or model.encoder.slot.weight.shape != (6, 256):
        raise ValueError("expected a six-slot V25+ policy")
    wide = Grid10Policy()
    old = model.state_dict()
    state = wide.state_dict()
    for key in state:
        if key.startswith("split."):
            continue
        if key == "encoder.slot.weight":
            slots = old[key]
            state[key] = torch.cat((slots, slots[[3, 3, 4, 4]]))
        else:
            state[key] = old[key]
    wide.load_state_dict(state, strict=True)
    return wide.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    old = torch.jit.load(str(args.source), map_location="cpu").eval()
    wide = torch.jit.script(migrate(old))
    with args.output.open("xb") as out:
        torch.jit.save(wide, out)
    args.output.chmod(0o400)


if __name__ == "__main__":
    main()
