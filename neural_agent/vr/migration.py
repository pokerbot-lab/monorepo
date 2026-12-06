"""Deterministic CPU migration, before collection; never rewrites the parent."""
from types import SimpleNamespace
import torch

from .fit import _read_head, save_head, validate_adamw


def migrate_actor(source, output, role, iteration, old, new, steps, lr, adam):
    if role not in ("R", "r") or old.hand_features or not new.hand_features or steps < 1:
        raise ValueError("invalid actor migration boundary")
    state = _read_head(source, role, iteration, old)
    before, _ = old.build(role, "cpu")
    before.load_state_dict(state["model"])
    after, count = new.build(role, "cpu")
    weights = after.state_dict()
    extra = {"feature_projection.weight"}
    if set(weights) != set(state["model"]) | extra or torch.count_nonzero(weights["feature_projection.weight"]):
        raise ValueError("invalid migration tensor inventory")
    for k, v in state["model"].items():
        if weights[k].shape != v.shape or weights[k].dtype != v.dtype:
            raise ValueError("incompatible source tensor")
        weights[k] = v
    after.load_state_dict(weights)
    spec = SimpleNamespace(architecture=new, role=role, iteration=iteration, learning_rate=lr, adamw=adam)
    def optimizer(model):
        return torch.optim.AdamW(model.parameters(), lr=lr, **adam.args(), foreach=False, fused=False)
    src, dst = optimizer(before), optimizer(after)
    src.load_state_dict(state["adamw"])
    validate_adamw(src, spec, steps)
    named = dict(before.named_parameters())
    for name, p in after.named_parameters():
        if name in named:
            dst.state[p] = src.state[named[name]]
        elif name in extra:
            dst.state[p] = dict(step=next(iter(src.state.values()))["step"].clone(),
                                exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
        else:
            raise ValueError("unexpected optimizer parameter")
    validate_adamw(dst, spec, steps)
    save_head(output, after, spec, dst)
    return count
