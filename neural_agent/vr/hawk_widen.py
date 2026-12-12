"""Widen an existing V3 policy to consume the derived ratio features.

The derived block is appended to the table token, so widening is a pure
zero-padding of the first Linear: every old column keeps its weight and the new
columns start at zero. The widened model is therefore *identical* to the old one
on every input until training moves the new weights, which is what lets us keep
the whole existing ladder instead of restarting from scratch.

    python -m neural_agent.vr.hawk_widen old.pt new.pt
"""
import argparse
import sys

import torch

from .networks_v3 import DERIVED, V3TableEncoder, build_v3_policy


def widen_state(old):
    """Grow a loaded V3 policy in memory; output equals the input until trained."""
    state = old.state_dict()
    model = build_v3_policy(derived=True)
    fresh = model.state_dict()
    widened = {
        "encoder.table.0.weight": ("table", DERIVED),
    }
    merged = {}
    for name, tensor in state.items():
        if name in widened:
            kind, pad = widened[name]
            grown = torch.zeros_like(fresh[name])
            grown[:, : tensor.shape[1]] = tensor
            if pad != fresh[name].shape[1] - tensor.shape[1]:
                raise SystemExit(f"{name}: unexpected input width {tensor.shape[1]}")
            merged[name] = grown
        elif name in fresh and fresh[name].shape == tensor.shape:
            merged[name] = tensor
        elif name.startswith(("features.", "encoder.card_roles", "encoder.chip_fields",
                              "encoder.frequencies", "encoder.action.0.weight")):
            pass  # non-persistent buffers and the separately padded action layer
        else:
            print(f"widen: skipping {name} {tuple(tensor.shape)}", file=sys.stderr)
    for name in ("encoder.action.0.weight",):
        if name in state:
            grown = torch.zeros_like(fresh[name])
            grown[:, : state[name].shape[1]] = state[name]
            merged[name] = grown
    missing = model.load_state_dict(merged, strict=False)
    if missing.unexpected_keys:
        print(f"widen: unexpected {missing.unexpected_keys}", file=sys.stderr)
    model.eval()
    return model


def widen(source, target=None):
    old = torch.jit.load(str(source), map_location="cpu")
    model = widen_state(old)
    if target is not None:
        torch.jit.save(torch.jit.script(model), str(target))
    return model


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("target")
    a = p.parse_args(argv)
    widen(a.source, a.target)
    print(f"wrote {a.target} (+{DERIVED} derived inputs)")


if __name__ == "__main__":
    main()
