"""Score independent league advantages and optionally run a small CPU R pilot."""

import base64
import hashlib
import json
import math
import random
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..artifacts import ArtifactCache, ArtifactTransferError
from . import vr_pb2 as pb
from .buffers import Advantage
from .dataset import iter_shard
from .fit import AdamWSettings, Fit, Head, Spec, configure_device, load_adamw, load_head
from .losses import cumulative_target
from .observations import collate


def paired_episode_stats(before, after, episodes, attempts):
    """Row-weighted loss difference; cluster its uncertainty by whole redeal."""
    if not len(before) or not len(before) == len(after) == len(episodes) or attempts < 2:
        raise ValueError("invalid held-out sample")
    if not np.all(np.isfinite(before)) or not np.all(np.isfinite(after)) or not np.all((0 <= episodes) & (episodes < attempts)):
        raise ValueError("invalid held-out loss or episode")
    delta = (after - before).mean()
    sizes = np.bincount(episodes, minlength=attempts)
    sums = np.bincount(episodes, weights=after - before, minlength=attempts)
    width = 1.96 * (sums - delta * sizes).std(ddof=1) / (math.sqrt(attempts) * sizes.mean())
    return {
        "before": float(before.mean()), "after": float(after.mean()), "delta": float(delta),
        "episode_ci95": [float(delta - width), float(delta + width)],
    }


def weight(cache, w, device):
    with cache.fetch(pb.Link(**w["file"])) as path:
        return load_head(path, w["role"], w["iteration"], Head(**w["shape"]), device)


@torch.inference_mode()
def squared_errors(rows, nets, initial, clock, alpha, device):
    out = [[] for _ in nets]
    for k in range(0, len(rows), 128):
        examples = rows[k:k + 128]
        x = collate([o for _, o, _ in examples], device)
        legal = x[-1]
        y = torch.as_tensor([a for _, _, a in examples], dtype=torch.float32, device=device)
        if initial is not None:
            p0 = initial(*x)
            y = cumulative_target(p0, y, legal, clock, alpha)
        for model, result in zip(nets, out):
            p = p0 if initial is not None and model is initial else model(*x)
            result.append((p - y).masked_fill(~legal, 0).square().sum(1).double().cpu().numpy())
    return [np.concatenate(a) for a in out]


@torch.inference_mode()
def squared_errors_variants(rows, nets, initial, clock, alpha, device, cap):
    """Return (unclipped, clipped) row errors for each network."""
    unclipped, clipped = [[] for _ in nets], [[] for _ in nets]
    for k in range(0, len(rows), 128):
        examples = rows[k:k + 128]
        x = collate([o for _, o, _, _ in examples], device)
        legal = x[-1]
        raw = torch.as_tensor([a for _, _, a, _ in examples], dtype=torch.float32, device=device)
        if initial is not None:
            p0 = initial(*x)
            target = cumulative_target(p0, raw, legal, clock, alpha)
        else:
            target = raw
        capped = target.clamp(-cap, cap) if cap > 0 else target
        for i, model in enumerate(nets):
            p = initial(*x) if initial is not None and model is initial else model(*x)
            unclipped[i].append((p - target).masked_fill(~legal, 0).square().sum(1).double().cpu().numpy())
            clipped[i].append((p - capped).masked_fill(~legal, 0).square().sum(1).double().cpu().numpy())
    return [np.concatenate(a) for a in unclipped], [np.concatenate(a) for a in clipped]


def pilot_fit(job, before, pilot, cache, rows, attempts, device):
    rows = [(e, o, t) for e, o, t, _ in rows]
    # This is deliberately not a reconstruction of the original 140k-row
    # CUDA fit. Within this isolated CPU experiment, epoch four is the exact
    # prefix of epoch eight, on the same sampled training corpus and AdamW.
    initial = weight(cache, before, device)
    seed = pilot["seed"]
    rng = random.Random(seed ^ job["seed"])
    sample_limit, batch = 12288, 512
    train, seen = [], 0
    for shard in pilot["shards"]:
        receipt = json.loads(base64.b64decode(shard["receipt"], validate=True))
        with cache.fetch(pb.Link(**shard["file"]), retain=False) as path:
            for a, transition in iter_shard(path, job["iteration"], receipt):
                # The transition carries the frozen traverser's identity even
                # when the state is inherited HU.
                if not isinstance(a, tuple) or (transition.lineup & 7) != pilot["agent"]:
                    continue
                seen += 1
                slot = seen - 1 if seen <= sample_limit else rng.randrange(seen)
                if slot < sample_limit:
                    ex = Advantage(*a, job["iteration"])
                    if slot == len(train):
                        train.append(ex)
                    else:
                        train[slot] = ex
    if len(train) < batch:
        raise ValueError("too few sealed training rows for the CPU R pilot")
    steps = math.ceil(len(train) / batch)
    clock = job["iteration"] + job["offset"]
    plan = hashlib.sha256(f'vr-holdout-pilot-v1:{job["plan_sha256"]}:{job["seed"]}:{pilot["agent"]}'.encode()).hexdigest()
    spec = Spec("R", job["iteration"], plan, Head(**before["shape"]), seed,
                steps * 8, batch, pilot["learning_rate"], job["alpha"], job["gamma"],
                microbatch=batch, carry_adam=True,
                adamw=AdamWSettings(**pilot["adamw"]), carried_steps=pilot["carried_steps"],
                advantage_epochs=8, league_offset=job["offset"], r_target_cap=pilot.get("r_target_cap", 0.),
                prior_learning_rate=pilot.get("prior_learning_rate", 0.))
    with cache.fetch(pb.Link(**before["file"])) as path:
        fit = Fit(spec, device, train, {"R": initial}, load_adamw(path, spec))
    episodes = np.asarray([i for i, _, _ in rows])
    initial_losses, = squared_errors(rows, [initial], initial, clock, job["alpha"], device)
    measured = {}
    losses = {}
    log = sys.stderr
    print(f'vr R pilot A{pilot["agent"]}: {len(train)} training rows at batch {batch}', file=log, flush=True)
    for e in range(1, 9):
        for _ in range(steps):
            fit.advance()
        if e not in (4, 8):
            continue
        loss, = squared_errors(rows, [fit.model.eval()], initial, clock, job["alpha"], device)
        losses[e] = loss
        measured[f"epoch{e}"] = paired_episode_stats(initial_losses, loss, episodes, attempts)
        print(f'vr R pilot epoch {e}: holdout {loss.mean():.6f}', file=log, flush=True)
    return {
        "agent": pilot["agent"], "sampled_train_rows": len(train), "eligible_sampled_shards_rows": seen,
        "batch": batch, "steps_per_epoch": steps, **measured,
        "epoch8_minus_epoch4": paired_episode_stats(losses[4], losses[8], episodes, attempts),
    }


def evaluate(job, cache, device):
    clock, alpha = job["iteration"] + job["offset"], job["alpha"]
    report = {k: job[k] for k in ("run", "iteration", "plan_sha256", "schedule_sha256", "seed")}
    report.update(protocol="pokerlab-vr-league-holdout-v1", metric="masked squared error per advantage row",
                  targets="clipped and unclipped", collection_clock=clock, r_target_cap=job.get("r_target_cap", 0),
                  learners=[])
    pilot = job.get("pilot")
    probe = None
    for agent, item in enumerate(job["learners"], 1):
        rows = [(r["episode"], base64.b64decode(r["observation"], validate=True), r["target"], r.get("group", "self")) for r in item["rows"]]
        head = {k: {w["role"]: w for w in item[k]} for k in ("before", "after")}
        episodes = np.asarray([i for i, _, _, _ in rows])
        a = {k: item[k] for k in ("attempts", "forced", "aborted")}
        a["exact_terminal"] = item.get("exact_terminal", 0)
        a.update(agent=agent, rows=len(rows), acting=int(len(np.unique(episodes))))
        cap = job.get("r_target_cap", 0)
        for role in ("R", "r"):
            initial, fitted = (weight(cache, head[k][role], device) for k in ("before", "after"))
            if role == "R":
                unclipped, clipped = squared_errors_variants(rows, [initial, fitted], initial, clock, alpha, device, cap)
                a["R"] = paired_episode_stats(unclipped[0], unclipped[1], episodes, item["attempts"])
                a["R_clipped"] = paired_episode_stats(clipped[0], clipped[1], episodes, item["attempts"])
                a["R_unclipped"] = dict(a["R"])
            else:
                before_loss, after_loss = squared_errors([(e, o, t) for e, o, t, _ in rows], [initial, fitted], None, clock, alpha, device)
                a["r"] = paired_episode_stats(before_loss, after_loss, episodes, item["attempts"])
            a[role]["before_sha256"], a[role]["after_sha256"] = (head[k][role]["file"]["sha256"] for k in ("before", "after"))
        for role, key in (("R", "R"), ("r", "r")):
            a["by_source"] = a.get("by_source", {})
            a["by_source"][role] = {}
            for group in sorted({r[3] for r in rows}):
                subset = [r for r in rows if r[3] == group]
                if not subset:
                    continue
                sub_episodes = np.asarray([r[0] for r in subset])
                if role == "R":
                    before_net, after_net = weight(cache, head["before"]["R"], device), weight(cache, head["after"]["R"], device)
                    unclipped, clipped = squared_errors_variants(subset, [before_net, after_net], before_net, clock, alpha, device, cap)
                    a["by_source"][role][group] = paired_episode_stats(unclipped[0], unclipped[1], sub_episodes, item["attempts"])
                    a["by_source"].setdefault("R_clipped", {})[group] = paired_episode_stats(clipped[0], clipped[1], sub_episodes, item["attempts"])
                else:
                    before_net, after_net = weight(cache, head["before"]["r"], device), weight(cache, head["after"]["r"], device)
                    before_loss, after_loss = squared_errors([(e, o, t) for e, o, t, _ in subset], [before_net, after_net], None, clock, alpha, device)
                    a["by_source"][role][group] = paired_episode_stats(before_loss, after_loss, sub_episodes, item["attempts"])
        report["learners"].append(a)
        print(f'vr holdout A{agent}, {a["rows"]} rows: R unclipped {a["R"]["before"]:.5f} -> {a["R"]["after"]:.5f}; '
              f'R clipped {a["R_clipped"]["before"]:.5f} -> {a["R_clipped"]["after"]:.5f}; '
              f'r {a["r"]["before"]:.5f} -> {a["r"]["after"]:.5f}', file=sys.stderr, flush=True)
        if pilot is not None and pilot["agent"] == agent and a["R"]["delta"] > 0:
            probe = (head["before"]["R"], rows, item["attempts"])
    if pilot is not None:
        if probe is None:
            report["pilot"] = {"agent": pilot["agent"], "skipped": "committed R did not worsen on this holdout"}
        else:
            before, rows, attempts = probe
            report["pilot"] = pilot_fit(job, before, pilot, cache, rows, attempts, device)
    return report


def main():
    try:
        job = json.load(sys.stdin)
        device = configure_device("cpu", int(sys.argv[1]))
        with TemporaryDirectory(prefix="vr-holdout-eval-", dir=sys.argv[2] or None) as scratch:
            report = evaluate(job, ArtifactCache(scratch, 160 << 20), device)
        json.dump(report, sys.stdout, allow_nan=False, indent=2)
        print()
    except Exception as exc:
        import traceback
        traceback.print_exc()
        msg = str(exc) if isinstance(exc, (ValueError, ArtifactTransferError)) else type(exc).__name__
        print("VR holdout:", msg[:256] if "://" not in msg else type(exc).__name__, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
