"""Mirror Ascent (or BR-lite) over bounded Hawk external-sampling rows."""
import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import os

import numpy as np
import torch

from .fit import configure_device
from .hawk_math import age_weights, awr_target, br_target, masked_cross_entropy, masked_log_probs, mirror_target, policy_entropy, regret_target, rnad_target
from .hawk_replay import load_all, load_reservoir
from .observations import collate
from ..proto.lab_pb2 import Observation


def mix_advantage(advantages, inputs, critic, blend):
    """Blend the critic into the rollout advantage without touching the corpus.

    Rows keep the raw empirical estimate so a refit never trains on its own
    previous prediction; the critic only shapes the R-NaD target in memory.
    """
    if critic is None or blend <= 0:
        return advantages
    with torch.no_grad():
        predicted = critic(*inputs).float()
    return (1.0 - blend) * advantages + blend * predicted


def observation_street(observation):
    """0 preflop, 1 flop, 2 turn, 3 river."""
    o = Observation.FromString(observation)
    return int(o.globals[0])


def build_dataset(rows, aggregate=False):
    if aggregate:
        merged = {}
        for obs, target, iteration in rows:
            item = merged.get(obs)
            if item is None:
                merged[obs] = [np.asarray(target, dtype=np.float64), 1, iteration]
            else:
                item[0] += np.asarray(target, dtype=np.float64)
                item[1] += 1
                item[2] = max(item[2], iteration)
        obs = list(merged)
        adv = torch.from_numpy(np.asarray([merged[key][0] / merged[key][1] for key in obs], dtype=np.float32))
        iterations = torch.tensor([merged[key][2] for key in obs], dtype=torch.float32)
        return obs, adv, iterations
    obs = [r[0] for r in rows]
    adv = torch.tensor([r[1] for r in rows], dtype=torch.float32)
    iterations = torch.tensor([r[2] for r in rows], dtype=torch.float32)
    return obs, adv, iterations


class RegretBook:
    def __init__(self, path):
        self.path = Path(path) if path else None
        self.entries = {}
        if self.path and self.path.exists():
            data = np.load(self.path, allow_pickle=True)
            for obs, regret in zip(data["obs"], data["regrets"]):
                self.entries[hashlib.sha256(bytes(obs)).hexdigest()] = [bytes(obs), np.asarray(regret, dtype=np.float64)]

    def update(self, rows):
        for obs, target, _ in rows:
            key = hashlib.sha256(obs).hexdigest()
            item = self.entries.get(key)
            if item is None:
                self.entries[key] = [obs, np.asarray(target, dtype=np.float64)]
            else:
                item[1] += np.asarray(target, dtype=np.float64)

    def dataset(self):
        obs = [item[0] for item in self.entries.values()]
        adv = torch.from_numpy(np.stack([item[1] for item in self.entries.values()], axis=0).astype(np.float32))
        iterations = torch.ones(len(obs), dtype=torch.float32)
        return obs, adv, iterations

    def save(self):
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.path,
                            obs=np.asarray([item[0] for item in self.entries.values()], dtype=object),
                            regrets=np.stack([item[1] for item in self.entries.values()], axis=0))


def evaluate(model, target_model, obs, adv, legal_weights, dev, eta, batch=512, mode="mirror", temperature=0.5, reference_model=None, awr_tau=0.05, awr_clip=0.15, reg_model=None, eta_reg=0.0, adv_scale=0.0, critic=None, critic_blend=0.0, parent_model=None, eta_step=0.0):
    total = ce = correct = eligible = n = 0
    weight = 0.0
    entropy = 0.0
    with torch.no_grad():
        for k in range(0, len(obs), batch):
            x = collate(obs[k:k + batch], dev)
            a = adv[k:k + batch].to(dev)
            legal = x[-1]
            a = mix_advantage(a, x, critic, critic_blend)
            p = model(*x).float()
            target_policy = target_model(*x).float()
            if mode == "mirror":
                scale = a.std().clamp_min(1e-6) if adv_scale <= 0 else torch.tensor(adv_scale, device=dev)
                if (reg_model is not None and eta_reg > 0) or (parent_model is not None and eta_step > 0):
                    reg_policy = reg_model(*x).float() if reg_model is not None else target_policy
                    parent_policy = parent_model(*x).float() if parent_model is not None else None
                    target = rnad_target(target_policy, a, legal, eta, scale, reg_policy, eta_reg,
                                         parent_policy, eta_step)
                else:
                    target = mirror_target(target_policy, a, legal, eta, scale)
            elif mode == "awr":
                with torch.no_grad():
                    base = reference_model(*x).float()
                target = awr_target(base, a, legal, awr_tau, clip=awr_clip)
            elif mode == "policy":
                target = a.clamp_min(0)
                target = target / target.sum(1, keepdim=True).clamp_min(1e-12)
            elif mode == "regret":
                target = regret_target(a, legal)
            else:
                target = br_target(a, legal, temperature)
            logp = p.clamp_min(1e-12).log().masked_fill(~legal, -torch.inf)
            ce += float(masked_cross_entropy(target, logp, legal).mul(legal_weights[k:k + batch].to(dev)).sum())
            correct += float((p.argmax(1) == target.argmax(1)).mul(legal_weights[k:k + batch].to(dev)).sum())
            eligible += len(p)
            weight += float(legal_weights[k:k + batch].sum())
            total += float((p * a * legal).sum())
            entropy += float(policy_entropy(p, legal).mul(legal_weights[k:k + batch].to(dev)).sum())
            n += len(obs[k:k + batch])
    weight = max(1e-12, weight)
    return {"value": total / n, "entropy": entropy / weight, "cross_entropy": ce / weight,
            "top1": correct / weight, "eligible": eligible}


def drift_report(model, base_model, obs, adv, legal_weights, dev, eta, reg_model, eta_reg,
                 adv_scale=0.0, batch=512, prev_model=None, critic=None, critic_blend=0.0,
                 parent_model=None, eta_step=0.0):
    """Measure how far one cycle actually moves the policy.

    `target_shift` is the logit distance the R-NaD target asks for; `drift_reg`
    and `drift_prev` are the distances the fitted model actually reached. When
    target_shift is far below drift_prev the update is dominated by fitting
    noise instead of the advantage signal.
    """
    sums = {"target_shift": 0.0, "drift_reg": 0.0, "drift_prev": 0.0,
            "kl_reg": 0.0, "argmax_reg": 0.0, "adv_std": 0.0}
    weight = 0.0
    with torch.no_grad():
        for k in range(0, len(obs), batch):
            x = collate(obs[k:k + batch], dev)
            a = adv[k:k + batch].to(dev)
            legal = x[-1]
            a = mix_advantage(a, x, critic, critic_blend)
            w = legal_weights[k:k + batch].to(dev)
            p = model(*x).float()
            base = base_model(*x).float()
            reg_policy = reg_model(*x).float()
            count = legal.float().sum(1).clamp_min(1.0)
            scale = a.std().clamp_min(1e-6) if adv_scale <= 0 else torch.tensor(adv_scale, device=dev)
            parent_policy = parent_model(*x).float() if parent_model is not None else None
            target = rnad_target(base, a, legal, eta, scale, reg_policy, eta_reg, parent_policy, eta_step)
            logp = masked_log_probs(p, legal)
            logbase = masked_log_probs(base, legal)
            logreg = masked_log_probs(reg_policy, legal)
            logtarget = masked_log_probs(target, legal)
            sums["target_shift"] += float(((logtarget - logbase).abs().masked_fill(~legal, 0).sum(1) / count * w).sum())
            sums["drift_reg"] += float(((logp - logreg).abs().masked_fill(~legal, 0).sum(1) / count * w).sum())
            if prev_model is not None:
                prev = prev_model(*x).float()
                logprev = masked_log_probs(prev, legal)
                sums["drift_prev"] += float(((logp - logprev).abs().masked_fill(~legal, 0).sum(1) / count * w).sum())
            sums["kl_reg"] += float(((p * (logp - logreg)).masked_fill(~legal, 0).sum(1) * w).sum())
            sums["argmax_reg"] += float(((p.argmax(1) == reg_policy.argmax(1)).float() * w).sum())
            sums["adv_std"] += float(scale) * len(a)
            weight += float(w.sum())
    weight = max(weight, 1e-6)
    out = {key: (value / weight if key != "adv_std" else value / max(1, len(obs))) for key, value in sums.items()}
    return out


def ingest(api, path, payload):
    if not api:
        return
    try:
        body = json.dumps(payload).encode()
        req = urllib.request.Request(api + path, data=body, headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=2).close()
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(f"hawk ingest {path}: {exc}", flush=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    socket_path = os.environ.get("HAWK_POOL_SOCKET")
    if socket_path and os.environ.get("HAWK_POOL_INSIDE") != "1":
        from .hawk_pool_client import call
        pool_env = {k: os.environ[k] for k in ("HAWK_TRAIN_CRITIC", "HAWK_CRITIC", "HAWK_CRITIC_BLEND") if k in os.environ}
        reply = call(socket_path, {"id": 0, "env": pool_env, "cmd": "train", "args": argv})
        if reply.get("error"):
            raise SystemExit(reply["error"])
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rows", type=Path, help="Parquet/JSONL shard, or a directory of shards")
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--holdout", type=Path, help="fresh holdout corpus; defaults to a 10% row split")
    p.add_argument("--reservoir", type=int, default=5_000_000)
    p.add_argument("--iteration", type=int, default=0, help="current iteration T for age weights")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--microbatch", type=int, default=1024)
    p.add_argument("--eta", type=float, default=0.01)
    p.add_argument("--eta-reg", type=float, default=0.0, help="R-NaD anchor strength")
    p.add_argument("--reg-reference", type=Path, default=None, help="frozen R-NaD anchor policy")
    p.add_argument("--previous", type=Path, default=None, help="previous checkpoint for drift diagnostics")
    p.add_argument("--parent", type=Path, default=None, help="policy from two cycles back for the R-NaD step term")
    p.add_argument("--eta-step", type=float, default=0.0, help="weight of the log pi_k - log pi_{k-1} term")
    p.add_argument("--critic", type=Path, default=None, help="TorchScript advantage critic mixed into the in-memory target")
    p.add_argument("--critic-blend", type=float, default=0.0, help="critic weight in the in-memory advantage blend")
    p.add_argument("--preflop-weight", type=float, default=1.0, help="loss weight multiplier for preflop rows")
    p.add_argument("--flop-weight", type=float, default=1.0, help="loss weight multiplier for flop rows")
    p.add_argument("--turn-weight", type=float, default=1.0, help="loss weight multiplier for turn rows")
    p.add_argument("--river-weight", type=float, default=1.0, help="loss weight multiplier for river rows")
    p.add_argument("--adv-scale", type=float, default=0.0,
                   help="fixed advantage scale; 0 standardizes by the per-batch std")
    p.add_argument("--mode", choices=["mirror", "br", "regret", "awr", "policy"], default="mirror")
    p.add_argument("--awr-tau", type=float, default=0.05)
    p.add_argument("--awr-clip", type=float, default=0.15)
    p.add_argument("--spread-weight-min", type=float, default=0.0,
                   help="AWR row weight floor by legal advantage spread; 0 disables")
    p.add_argument("--warmup-inputs", action="store_true",
                   help="train only the widened input layers and the head; use a high lr")
    p.add_argument("--freeze-feature-projection", action="store_true",
                   help="with --unfreeze-encoder, keep the global feature projection frozen")
    p.add_argument("--lr-head", type=float, default=1e-4)
    p.add_argument("--aggregate", action="store_true", help="average advantage rows by info-state before fitting")
    p.add_argument("--regret-state", type=Path, default=None, help="persistent cumulative regret table")
    p.add_argument("--br-temperature", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-min", type=float, default=0.0, help="cosine floor; 0 keeps a flat lr")
    p.add_argument("--reference", type=Path, default=None, help="frozen V2 policy for BR KL regularization")
    p.add_argument("--kl-beta", type=float, default=0.0)
    p.add_argument("--freeze-encoder", action="store_true", help="train only the policy head")
    p.add_argument("--unfreeze-last-block", action="store_true", help="with --freeze-encoder, keep the last Transformer block trainable")
    p.add_argument("--unfreeze-encoder", action="store_true", help="keep card embeddings frozen but train the encoder and head")
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--entropy-beta", type=float, default=0.01)
    p.add_argument("--entropy-threshold", type=float, default=0.1)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=20261231)
    p.add_argument("--api", default="", help="Hawk dashboard API, e.g. http://127.0.0.1:8788")
    p.add_argument("--run", default="vr-hawk-v24")
    p.add_argument("--line", default="line-00")
    p.add_argument("--head", default="policy")
    a = p.parse_args(argv)
    if a.batch < 1 or a.microbatch < 1 or a.microbatch > a.batch:
        p.error("batch/microbatch must be positive and microbatch <= batch")

    dev = configure_device(a.device, 2)
    corpus = load_reservoir(a.rows, a.reservoir, a.seed)
    regret_book = None
    if a.mode == "regret" and a.regret_state is not None:
        regret_book = RegretBook(a.regret_state)
        regret_book.update(corpus.rows)
        obs, adv, iterations = regret_book.dataset()
    else:
        obs, adv, iterations = build_dataset(corpus.rows, a.aggregate)
    if a.mode == "awr":
        flat = adv.abs().flatten()
        p99 = float(torch.quantile(flat, 0.99)) if flat.numel() else 0.0
        clip_frac = float((flat > a.awr_clip).float().mean()) if flat.numel() else 0.0
        print(f"awr_scale rows={len(obs)} abs_mean={float(flat.mean()):.5f} "
              f"std={float(adv.std()):.5f} p99={p99:.5f} clip_frac={clip_frac:.4f}", file=sys.stderr, flush=True)
    current = a.iteration or corpus.max_iteration or 1
    weights = age_weights(iterations, current)
    weights = (weights / weights.max().clamp_min(1e-6)).clamp_min(1e-6)

    if a.holdout is not None:
        hold_rows = load_all(a.holdout)
        hold_obs, hold_adv, hold_iter = build_dataset(hold_rows)
        hold_weights = age_weights(hold_iter, current)
    else:
        rng = np.random.default_rng(a.seed)
        order = rng.permutation(len(obs))
        hold_n = max(1, len(order) // 10)
        hold = torch.tensor(order[:hold_n], dtype=torch.long)
        train = torch.tensor(order[hold_n:], dtype=torch.long)
        hold_obs, hold_adv, hold_weights = [obs[i] for i in hold], adv[hold], weights[hold]
        obs, adv, weights = [obs[i] for i in train], adv[train], weights[train]
    if not obs:
        raise SystemExit("empty training corpus")
    street_multipliers = [a.preflop_weight, a.flop_weight, a.turn_weight, a.river_weight]
    if any(w != 1.0 for w in street_multipliers):
        street = torch.tensor([street_multipliers[observation_street(o)] for o in obs], dtype=torch.float32)
        weights = weights * street
        print(json.dumps({"street_weights": street_multipliers, "rows": len(obs)}), file=sys.stderr, flush=True)
    planned_steps = ((len(obs) + a.batch - 1) // a.batch) * a.epochs

    model = torch.jit.load(str(a.model), map_location=dev)
    for name, q in model.named_parameters():
        if a.warmup_inputs:
            q.requires_grad_(name.startswith(("encoder.table.0.", "encoder.action.0.", "head.")))
            continue
        trainable = (not a.freeze_encoder or name.startswith("head.")
                     or (a.unfreeze_encoder and not (name.startswith("encoder.card_id.") or name.startswith("encoder.rank.") or name.startswith("encoder.suit.") or name.startswith("encoder.card_role.") or (a.freeze_feature_projection and name.startswith("feature_projection."))))
                     or (a.unfreeze_last_block and
                         (name.startswith("encoder.encoder.layers.2.") or name.startswith("encoder.encoder.norm."))))
        q.requires_grad_(trainable)
    # Mirror Ascent targets come from the policy that generated the corpus,
    # not from the policy being updated in this epoch. Recomputing targets
    # from the updated model creates a self-sharpening fixed point.
    target_model = torch.jit.load(str(a.model), map_location=dev).eval()
    for q in target_model.parameters():
        q.requires_grad_(False)
    reg_model = None
    if a.reg_reference is not None:
        reg_model = torch.jit.load(str(a.reg_reference), map_location=dev).eval()
        for q in reg_model.parameters():
            q.requires_grad_(False)
    parent_model = None
    if a.parent is not None:
        parent_model = torch.jit.load(str(a.parent), map_location=dev).eval()
        for q in parent_model.parameters():
            q.requires_grad_(False)
    prev_model = None
    if a.previous is not None:
        prev_model = torch.jit.load(str(a.previous), map_location=dev).eval()
        for q in prev_model.parameters():
            q.requires_grad_(False)
    critic_model = None
    critic_blend = 0.0
    if os.environ.get("HAWK_TRAIN_CRITIC") == "1":
        critic_path = a.critic or os.environ.get("HAWK_CRITIC") or None
        if critic_path:
            critic_model = torch.jit.load(str(critic_path), map_location=dev).eval()
            for q in critic_model.parameters():
                q.requires_grad_(False)
            critic_blend = a.critic_blend if a.critic_blend > 0 else float(os.environ.get("HAWK_CRITIC_BLEND", "0.35"))
            print(json.dumps({"critic": str(critic_path), "blend": critic_blend}), file=sys.stderr, flush=True)
    reference_model = None
    if a.reference is not None:
        reference_model = torch.jit.load(str(a.reference), map_location=dev).eval()
        for q in reference_model.parameters():
            q.requires_grad_(False)
    model.train()
    trainable = [(name, q) for name, q in model.named_parameters() if q.requires_grad]
    if not trainable:
        raise SystemExit("no trainable parameters after freeze")
    total_params = sum(q.numel() for _, q in model.named_parameters())
    train_params = sum(q.numel() for _, q in trainable)
    print(f"trainable params={train_params} total={total_params} ({100.0*train_params/max(1,total_params):.1f}%)",
          file=sys.stderr, flush=True)
    head = [q for name, q in trainable if name.startswith("head.")]
    body = [q for name, q in trainable if not name.startswith("head.")]
    groups = [{"params": body, "lr": a.lr}, {"params": head, "lr": a.lr_head}]
    opt = torch.optim.AdamW(groups, weight_decay=a.weight_decay)
    sched = None
    if a.lr_min > 0:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, planned_steps), eta_min=a.lr_min)
    a.out.mkdir(parents=True, exist_ok=True)
    history = []
    ingest(a.api, "/api/v1/ingest/stage", {
        "run": a.run, "iteration": current, "stage": "train",
        "detail": "Hawk Mirror Ascent", "done": 0, "total": max(1, planned_steps),
    })
    total_step = 0
    rng = np.random.default_rng(a.seed ^ 0x9E3779B9)
    for epoch in range(1, a.epochs + 1):
        perm = rng.permutation(len(obs))
        loss_sum = steps = 0
        for k in range(0, len(perm), a.batch):
            ix_np = perm[k:k + a.batch]
            ix = torch.tensor(ix_np, dtype=torch.long)
            target_adv = adv[ix].to(dev)
            legal_weight = weights[ix].to(dev)
            scale = target_adv.std().clamp_min(1e-6) if a.adv_scale <= 0 else torch.tensor(a.adv_scale, device=dev)
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(ix_np), a.microbatch):
                sub = ix_np[j:j + a.microbatch]
                x = collate([obs[i] for i in sub], dev)
                legal = x[-1]
                target_adv_mb = adv[sub].to(dev)
                if critic_model is not None:
                    target_adv_mb = mix_advantage(target_adv_mb, x, critic_model, critic_blend)
                    scale = target_adv_mb.std().clamp_min(1e-6)
                legal_weight_mb = weights[sub].to(dev)
                p = model(*x).float()
                logp = p.clamp_min(1e-12).log().masked_fill(~legal, -torch.inf)
                if a.mode == "mirror":
                    with torch.no_grad():
                        target_policy = target_model(*x).float()
                        if (reg_model is not None and a.eta_reg > 0) or (parent_model is not None and a.eta_step > 0):
                            reg_policy = reg_model(*x).float() if reg_model is not None else target_policy
                            parent_policy = parent_model(*x).float() if parent_model is not None else None
                            target = rnad_target(target_policy, target_adv_mb, legal, a.eta, scale, reg_policy,
                                                 a.eta_reg, parent_policy, a.eta_step)
                        else:
                            target = mirror_target(target_policy, target_adv_mb, legal, a.eta, scale)
                elif a.mode == "policy":
                    # The row target is already a policy (for example a solved
                    # river subgame); fit it directly.
                    target = target_adv_mb.clamp_min(0)
                    target = target / target.sum(1, keepdim=True).clamp_min(1e-12)
                elif a.mode == "regret":
                    target = regret_target(target_adv_mb, legal)
                elif a.mode == "awr":
                    with torch.no_grad():
                        base = reference_model(*x).float()
                    target = awr_target(base, target_adv_mb, legal, a.awr_tau, clip=a.awr_clip)
                else:
                    target = br_target(target_adv_mb, legal, a.br_temperature)
                ce = masked_cross_entropy(target, logp, legal)
                if a.kl_beta > 0 and reference_model is not None:
                    with torch.no_grad():
                        reference_p = reference_model(*x).float()
                    reference_logp = reference_p.clamp_min(1e-12).log().masked_fill(~legal, -torch.inf)
                    kl = (p * (logp - reference_logp).masked_fill(~legal, 0)).masked_fill(~legal, 0).sum(1)
                    ce = ce + a.kl_beta * kl
                if a.entropy_beta > 0:
                    h = policy_entropy(p, legal)
                    if float(h.mean().detach()) < a.entropy_threshold:
                        ce = ce - a.entropy_beta * h
                if a.spread_weight_min > 0 and a.mode == "awr":
                    hi = target_adv_mb.masked_fill(~legal, -torch.inf).max(1).values
                    lo = target_adv_mb.masked_fill(~legal, torch.inf).min(1).values
                    row_weight = (hi - lo).clamp_min(a.spread_weight_min)
                else:
                    row_weight = torch.ones_like(legal_weight_mb)
                weighted = legal_weight_mb * row_weight
                loss = (ce * weighted).sum() / weighted.sum().clamp_min(1e-6)
                (loss * len(sub) / len(ix_np)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched is not None:
                sched.step()
            loss_sum += float(loss.detach())
            steps += 1
            total_step += 1
            if total_step % 100 == 0:
                ingest(a.api, "/api/v1/ingest/metrics", {
                    "run": a.run, "iteration": current, "head": a.head, "line": a.line,
                    "step": total_step, "steps": planned_steps, "loss": float(loss.detach()),
                    "validation_loss": 0.0, "accuracy": 0.0, "entropy": 0.0,
                    "rows": len(obs), "peak_allocated_bytes": 0,
                })
        model.eval()
        metrics = evaluate(model, target_model, hold_obs, hold_adv, hold_weights, dev, a.eta,
                           mode=a.mode, temperature=a.br_temperature, reference_model=reference_model,
                           awr_tau=a.awr_tau, awr_clip=a.awr_clip, reg_model=reg_model, eta_reg=a.eta_reg,
                           adv_scale=a.adv_scale, critic=critic_model, critic_blend=critic_blend,
                           parent_model=parent_model, eta_step=a.eta_step)
        if reg_model is not None and a.eta_reg > 0 and a.mode == "mirror":
            metrics["drift"] = drift_report(model, target_model, hold_obs, hold_adv, hold_weights, dev,
                                            a.eta, reg_model, a.eta_reg, adv_scale=a.adv_scale,
                                            prev_model=prev_model, critic=critic_model, critic_blend=critic_blend,
                                            parent_model=parent_model, eta_step=a.eta_step)
            print(json.dumps({"drift": metrics["drift"]}), file=sys.stderr, flush=True)
        model.train()
        row = dict(iteration=current, epoch=epoch, train_loss=loss_sum / max(1, steps),
                   rows=len(obs), reservoir=len(corpus.rows), holdout=metrics)
        history.append(row)
        ingest(a.api, "/api/v1/ingest/metrics", {
            "run": a.run, "iteration": current, "head": a.head, "line": a.line,
            "step": total_step, "steps": planned_steps, "loss": row["train_loss"],
            "validation_loss": metrics.get("cross_entropy", 0.0), "accuracy": metrics.get("top1", 0.0),
            "entropy": metrics.get("entropy", 0.0), "rows": len(obs), "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0,
        })
        torch.jit.save(model, str(a.out / f"model-{epoch}.pt"))
        (a.out / "history.json").write_text(json.dumps(history, indent=2))
        print(json.dumps(row), flush=True)
    if regret_book is not None:
        regret_book.save()
    ingest(a.api, "/api/v1/ingest/stage", {
        "run": a.run, "iteration": current, "stage": "train",
        "detail": "Hawk fit complete", "done": total_step, "total": max(1, planned_steps),
    })


if __name__ == "__main__":
    main()
