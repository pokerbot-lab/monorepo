"""Package a sealed VR R/r pair for inference in Spin/Playground."""

import argparse
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch
from torch import nn

from ..artifacts import ArtifactCache, ArtifactTransferError
from . import vr_pb2 as pb
from .fit import Head, configure_device, load_head
from .losses import match_signed_scores


BUNDLE = "pokerlab-vr-playground-v1"
OBSERVATION = "obs-v2:grid-v1"
OUTPUT = "masked-probabilities:f32[B,6]"


class PlaygroundHeads(nn.Module):
    """Actor-only graph; forward is R+r, r_only is the R-only ablation."""

    def __init__(self, cumulative, instant, discount):
        super().__init__()
        self.cumulative, self.instant, self.discount = cumulative, instant, discount

    def _match(self, scores: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        if not bool(torch.isfinite(scores.masked_fill(~legal, 0)).all()):
            raise RuntimeError("nonfinite VR policy scores")
        return match_signed_scores(scores, legal)

    @torch.jit.export
    def r_only(self, cards: torch.Tensor, g: torch.Tensor, events: torch.Tensor,
               padding: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        scores = self.cumulative(cards, g, events, padding, legal).double().clamp_min(0) * self.discount
        return self._match(scores, legal)

    def forward(self, cards: torch.Tensor, g: torch.Tensor, events: torch.Tensor,
                padding: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        R = self.cumulative(cards, g, events, padding, legal).double()
        r = self.instant(cards, g, events, padding, legal).double()
        return self._match(R.clamp_min(0) * self.discount + r, legal)


def export_discount(m):
    iteration, alpha = m["iteration"], m["alpha"]
    agent, offset = m.get("agent", 0), m.get("cfr_offset", 0)
    if (m["bundle"] != BUNDLE or m["observation"] != OBSERVATION or m["output"] != OUTPUT or
            type(iteration) is not int or iteration < 1 or type(offset) is not int or offset < 0
            or type(agent) is not int or not 0 <= agent <= 3 or (agent == 0) != (offset == 0)
            or iteration + offset + 1 >= 1 << 31 or m["policy_iteration"] != iteration + offset + 1
            or not math.isfinite(alpha) or alpha <= 0):
        raise ValueError("invalid VR Playground export descriptor")
    return 1.0 / (1.0 + (iteration + offset) ** -alpha)


def export_heads(job, output):
    manifest = job["model"]
    m = json.loads(manifest)
    d = export_discount(m)
    iteration = m["iteration"]
    expected = {"R": m["cumulative_sha256"], "r": m["instant_sha256"]}
    models = {}
    device = configure_device("cpu", 2)
    with TemporaryDirectory(prefix="pack-", dir=output.parent) as scratch:
        cache = ArtifactCache(scratch, 0)
        for w in job["weights"]:
            role = w["role"]
            link = pb.Link(**w["file"])
            if w["iteration"] != iteration or role in models or expected.get(role) != link.sha256:
                raise ValueError("unexpected frozen VR export receipt")
            with cache.fetch(link, retain=False) as path:
                models[role] = load_head(path, role, iteration, Head(**w["shape"]), device)
        if set(models) != set(expected):
            raise ValueError("incomplete VR export head pair")
    graph = torch.jit.script(PlaygroundHeads(models["R"], models["r"], d).eval())
    with output.open("xb") as file:
        torch.jit.save(graph, file, _extra_files={"pokerlab.json": manifest})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        export_heads(json.load(sys.stdin), args.output)
    except Exception as exc:
        # Input contains signed links; do not dump it or arbitrary tracebacks.
        msg = str(exc) if isinstance(exc, (ValueError, ArtifactTransferError)) else type(exc).__name__
        print("VR Playground export:", msg[:256] if "://" not in msg else type(exc).__name__, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
