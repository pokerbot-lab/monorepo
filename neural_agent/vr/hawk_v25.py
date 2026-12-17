"""Hawk V25: one range-averaged Q vector per played decision."""
import argparse
import base64
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch

from .fit import configure_device
from .hawk_pool_client import call
from .hawk_widen import widen_state
from .networks_v3 import build_v3_policy
from .observations import collate
from ..proto.lab_pb2 import Observation


def grow(source):
    """Append four identity residual blocks, without reapplying the teacher."""
    wide = widen_state(source)
    model = build_v3_policy(derived=True, blocks=8)
    state = model.state_dict()
    for key, value in wide.state_dict().items():
        state[key] = value
    model.load_state_dict(state, strict=True)
    for block in model.encoder.encoder.layers[4:]:
        for projection in (block.self_attn.out_proj, block.ffn.out):
            torch.nn.init.zeros_(projection.weight)
            torch.nn.init.zeros_(projection.bias)
    return model.eval()


def migrate(source, output, probes):
    teacher = torch.jit.load(str(source), map_location="cpu").eval()
    model = torch.jit.script(grow(teacher))
    with torch.inference_mode():
        x = collate(probes, "cpu")
        expected = teacher(*x)
        actual = model(*x)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
    model.save(str(output))
    print(json.dumps({"model": str(output), "parameters": sum(p.numel() for p in model.parameters()),
                      "probes": len(probes), "max_diff": float((actual-expected).abs().max())}), flush=True)


def target(p, q, variance, ess, legal, tau):
    advantage = (q - (q*p).sum(1, keepdim=True)).masked_fill(~legal, 0)
    # Common temperature per row preserves the ordering of the estimates.
    uncertainty = ((variance*p).sum(1, keepdim=True) / ess.clamp_min(1)).sqrt()
    temp = (tau**2 + uncertainty.square()).sqrt()
    prior = p.clamp_min(1e-4).log().masked_fill(~legal, -torch.inf)
    return (prior + (advantage/temp).clamp(-4, 4)).softmax(-1)


def load_rows(directory, expected):
    rows = [[], []]
    for path in sorted(directory.glob("decisions-*.jsonl")):
        with path.open() as f:
            for line in f:
                r = json.loads(line)
                obs = base64.b64decode(r["obs"], validate=True)
                o = Observation.FromString(obs)
                g = o.globals
                if (sum(g[j]+g[j+1] for j in (16, 20, 24)) != g[15] or g[0] != r["street"]
                        or (g[1] == 2) != r["hu"] or r["ess"] < 1-1e-8):
                    raise ValueError("corrupt decision metadata")
                rows[int(r["tour"] % 10 == 0)].append((obs, r["p"], r["q"], r["adv_var"], r["ess"]))
    if [len(x) for x in rows] != [expected, expected//9]:
        raise ValueError(f"wrong root counts: {[len(x) for x in rows]}")
    return rows


def tensors(rows, dev, tau):
    obs, p, q, var, ess = zip(*rows)
    p, q, var, ess = [torch.tensor(v, dtype=torch.float32, device=dev) for v in (p, q, var, ess)]
    masks = torch.tensor([Observation.FromString(o).legal for o in obs], device=dev)
    actions = len(Observation.FromString(obs[0]).globals)-26
    if actions not in (6, 10) or any(v.shape != p.shape for v in (q, var)) or p.size(1) not in (actions, 10):
        raise ValueError("decision grid mismatch")
    if any(torch.count_nonzero(v[:, actions:]) for v in (p, q, var)):
        raise ValueError("unexpected values outside observation grid")
    p, q, var = (v[:, :actions] for v in (p, q, var))
    legal = masks[:, None].bitwise_and(1 << torch.arange(actions, device=dev)) != 0
    if (not torch.isfinite(torch.cat((p, q, var, ess[:, None]), 1)).all()
            or (p < 0).any() or (p[~legal] != 0).any() or (q < 0).any() or (q > 1).any()
            or (var < 0).any() or not torch.allclose(p.sum(1), torch.ones_like(ess), atol=1e-6)):
        raise ValueError("invalid policy, Q or variance")
    return obs, p, q, target(p, q, var, ess[:, None], legal, tau)


@torch.no_grad()
def evaluate(model, data, dev):
    obs, base, q, aim = data
    model.eval()
    fitted = torch.cat([model(*collate(obs[k:k+256], dev)).float() for k in range(0, len(obs), 256)])
    logp = fitted.clamp_min(1e-12).log()
    metrics = {
        "cross_entropy": -(aim*logp).sum(1),
        "entropy": -(fitted*logp).sum(1),
        "kl": (fitted*(logp-base.clamp_min(1e-12).log())).sum(1),
        "target_gain": ((aim-base)*q).sum(1),
        "fit_gain": ((fitted-base)*q).sum(1),
        "top1": (fitted.argmax(1) == aim.argmax(1)).float(),
    }
    report = {k: float(v.mean()) for k, v in metrics.items()}
    g = np.asarray([Observation.FromString(o).globals[:2] for o in obs])
    report["gain_by_group"] = {
        key: float(metrics["fit_gain"][torch.as_tensor(mask, device=dev)].mean())
        for key, mask in ([(f"street{i}", g[:, 0] == i) for i in range(4)]
                          + [("HU", g[:, 1] == 2), ("3max", g[:, 1] == 3)]) if mask.any()
    }
    report["max_base_diff"] = float((fitted-base).abs().max())
    if not all(math.isfinite(v) for v in report.values() if isinstance(v, float)):
        raise ValueError("non-finite validation")
    return report


def fit(a):
    dev = configure_device(a.device, 2)
    rows = load_rows(a.rows, a.roots)
    train, valid = [tensors(x, dev, a.tau) for x in rows]
    del rows
    model = torch.jit.load(str(a.source), map_location=dev)
    for param in model.parameters():
        param.requires_grad_(True)
    initial = evaluate(model, valid, dev)
    if initial["max_base_diff"] > 1e-4:
        raise ValueError(f"corpus/source mismatch: {initial}")
    a.out.mkdir(exist_ok=False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr/4)
    rng = np.random.default_rng(a.seed)
    history = []
    obs, p, _, aim = train
    model.train()
    agg = torch.zeros((), device=dev)
    last = 0
    for step in range(1, a.steps+1):
        # A separate random anchor minibatch against the frozen generating policy.
        ids = rng.integers(len(obs), size=a.batch+a.anchor_batch)
        x = collate([obs[i] for i in ids], dev)
        pred = model(*x).float()
        logp = pred.clamp_min(1e-12).log()
        ce = -(aim[ids[:a.batch]]*logp[:a.batch]).sum(1).mean()
        anchor = (pred[a.batch:]*(logp[a.batch:]-p[ids[a.batch:]].clamp_min(1e-12).log())).sum(1).mean()
        loss = ce + a.anchor*anchor
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        sched.step()
        agg += loss.detach()
        if step % 600 == 0 or step == a.steps:
            result = dict(step=step, rows=len(obs), holdout_rows=len(valid[0]), lr=sched.get_last_lr()[0],
                          train_loss=float(agg)/(step-last), holdout=evaluate(model, valid, dev))
            history.append(result)
            print(json.dumps(result), flush=True)
            (a.out/"history.json").write_text(json.dumps(history, indent=2))
            last = step
            agg.zero_()
            model.train()
    model.eval().save(str(a.out/"model.pt"))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if os.environ.get("HAWK_POOL_SOCKET") and not os.environ.get("HAWK_POOL_INSIDE"):
        reply = call(os.environ["HAWK_POOL_SOCKET"], {"cmd": "v25", "args": argv})
        if not reply.get("ok"):
            raise RuntimeError(reply)
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--probes", type=Path)
    parser.add_argument("--rows", type=Path)
    parser.add_argument("--roots", type=int, default=80000)
    parser.add_argument("--batch", type=int, default=192)
    parser.add_argument("--anchor-batch", type=int, default=64)
    parser.add_argument("--anchor", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=3.5e-5)
    parser.add_argument("--tau", type=float, default=0.045)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--seed", type=int, default=25001)
    parser.add_argument("--device", default="cuda")
    a = parser.parse_args(argv)
    torch.manual_seed(a.seed)
    if a.probes:
        from .hawk_replay import load_reservoir
        configure_device("cpu", 2)
        migrate(a.source, a.out, [r[0] for r in load_reservoir(a.probes, 512, a.seed).rows])
    else:
        if not a.rows or min(a.steps, a.batch, a.anchor_batch, a.tau, a.lr) <= 0:
            parser.error("training needs rows and positive budgets")
        fit(a)


if __name__ == "__main__":
    main()
