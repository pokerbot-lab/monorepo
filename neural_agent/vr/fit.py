"""Fit one head against an immutable iteration plan, with exact restart."""

from copy import deepcopy
from dataclasses import asdict, dataclass, field
import math
import os
import platform

import torch

from ..cancellation import ensure_active
from .buffers import step_seed
from .losses import (advantage_loss, critic_loss, critic_target,
                      cumulative_target, predictive_policy)
from .networks import build_head
from .observations import collate
from .replay import plan_advantage_epochs, plan_one_pass


MODEL_FORMAT = "pokerlab-vr-head-v1"
CHECKPOINT_FORMAT = "pokerlab-vr-fit-state-v1"
Q_TARGET_INTERVAL = 50


@dataclass(frozen=True)
class Head:
    width: int
    blocks: int
    ffn: int
    min_parameters: int
    max_parameters: int
    lineup: bool = False
    hand_features: bool = False

    def descriptor(self):
        data = asdict(self)
        if not self.lineup:
            del data["lineup"]
        if not self.hand_features:
            del data["hand_features"]
        return data

    def build(self, role, device):
        model, count = build_head(role, **self.descriptor())
        return model.to(device), count


@dataclass(frozen=True)
class AdamWSettings:
    beta1: float
    beta2: float
    epsilon: float
    decay: float
    max_norm: float

    def valid(self):
        return (all(0 <= b < 1 for b in (self.beta1, self.beta2))
                and all(math.isfinite(x) and x >= 0 for x in (self.epsilon, self.decay, self.max_norm))
                and self.epsilon > 0 and self.max_norm > 0)

    def args(self):
        return dict(betas=(self.beta1, self.beta2), eps=self.epsilon, weight_decay=self.decay)


@dataclass(frozen=True)
class Spec:
    role: str
    iteration: int
    plan: str
    architecture: Head
    seed: int
    steps: int
    batch: int
    learning_rate: float
    alpha: float = 2.3
    gamma: float = 2
    checkpoint_every: int = 0
    microbatch: int = 0
    # Fixed wire flags; preserve the deployed checkpoint descriptor and its order.
    reference_fit: bool = field(default=True, init=False)
    carry_adam: bool = False
    one_pass: bool = field(default=True, init=False)
    adamw: AdamWSettings | None = None
    carried_steps: int = 0
    advantage_epochs: int = 0
    league_offset: int = 0
    advantage_tail_fifths: int = 0
    r_target_cap: float = 0.
    prior_adamw_decay: float = 0.
    prior_learning_rate: float = 0.

    def validate(self):
        if (self.role not in ("R", "r", "Q") or self.iteration < 1
                or not isinstance(self.plan, str) or not re_sha256(self.plan)
                or not 0 <= self.seed < 1 << 64 or min(self.steps, self.batch) < 1
                or self.checkpoint_every < 0 or self.microbatch != self.batch
                or self.adamw is None or not self.adamw.valid() or self.carry_adam != (self.iteration > 1)
                or self.carried_steps < 0 or self.carried_steps and not self.carry_adam
                or not 0 <= self.advantage_epochs <= 16
                or bool(self.advantage_epochs) != (self.role in ("R", "r"))
                or not 0 <= self.advantage_tail_fifths <= 4
                or self.advantage_tail_fifths and not self.advantage_epochs
                or not math.isfinite(self.r_target_cap) or self.r_target_cap < 0
                or self.r_target_cap and (self.role != "R" or not self.league_offset or not self.advantage_epochs)
                or not math.isfinite(self.prior_adamw_decay) or self.prior_adamw_decay < 0
                or self.prior_adamw_decay and (
                    self.role != "r" or not self.league_offset or not self.advantage_epochs
                    or not self.carry_adam or self.prior_adamw_decay == self.adamw.decay)
                or not math.isfinite(self.prior_learning_rate) or self.prior_learning_rate < 0
                or self.prior_learning_rate and (self.role != "R" or not self.league_offset
                    or not self.carry_adam or self.prior_learning_rate == self.learning_rate)
                or self.league_offset < 0
                or self.architecture.lineup != bool(self.league_offset and self.role == "Q")
                or not all(math.isfinite(x) and x > 0 for x in (self.learning_rate, self.alpha, self.gamma))):
            raise ValueError("invalid VR fit descriptor")

    def checkpoint_spec(self):
        data = asdict(self)
        data["architecture"] = self.architecture.descriptor()
        for field in ("carry_adam", "carried_steps", "advantage_epochs", "league_offset",
                      "advantage_tail_fifths", "r_target_cap", "prior_adamw_decay", "prior_learning_rate"):
            if not data[field]:
                del data[field]
        return data


def re_sha256(text):
    return len(text) == 64 and all(x in "0123456789abcdef" for x in text)


def configure_device(device_name, threads):
    if threads < 1:
        raise ValueError("VR requires at least one Torch thread")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device(device_name)
    if device.type not in ("cuda", "cpu"):
        raise ValueError("unsupported VR device")
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    return device


def runtime_signature(device):
    return {
        "torch": str(torch.__version__), "threads": torch.get_num_threads(),
        "python": platform.python_version(), "machine": platform.machine(),
        "device": device.type, "runtime": torch.version.cuda if device.type == "cuda" else None,
        "name": torch.cuda.get_device_name(device) if device.type == "cuda" else torch.backends.cpu.get_cpu_capability(),
        "capability": tuple(torch.cuda.get_device_capability(device)) if device.type == "cuda" else None,
        "cublas": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def _read_head(path, role, iteration, architecture):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["format"], state["role"], state["iteration"], state["head"]) != (
             MODEL_FORMAT, role, iteration, architecture.descriptor()):
        raise ValueError("VR weights do not match the requested role, iteration or head")
    return state


def load_head(path, role, iteration, architecture, device):
    state = _read_head(path, role, iteration, architecture)
    model, _ = architecture.build(role, device)
    model.load_state_dict(state["model"])
    return model.eval().requires_grad_(False)


def load_adamw(path, spec):
    state = _read_head(path, spec.role, spec.iteration - 1, spec.architecture)
    if "adamw" not in state:
        raise ValueError(f"previous {spec.role} has no committed AdamW state")
    return state["adamw"]


def validate_adamw(optimizer, spec, steps, *, prior_decay=0., prior_lr=0.):
    group, = optimizer.param_groups
    expected = spec.adamw.args()
    if prior_decay:
        expected["weight_decay"] = prior_decay
    if (group.get("lr") != (prior_lr or spec.learning_rate)
            or any(group.get(k) != v for k, v in expected.items())
            or group.get("amsgrad") or group.get("maximize") or not group.get("decoupled_weight_decay")):
        raise ValueError("incompatible VR AdamW settings")
    params = group["params"]
    if not steps:
        if optimizer.state:
            raise ValueError("unexpected state in an unstepped VR AdamW")
        return
    if len(optimizer.state) != len(params):
        raise ValueError("incomplete VR AdamW state")
    for p in params:
        state = optimizer.state.get(p, {})
        count = state.get("step")
        if not isinstance(count, torch.Tensor) or count.ndim != 0 or count.item() != steps:
            raise ValueError("incorrect carried VR AdamW step")
        for key in ("exp_avg", "exp_avg_sq"):
            tensor = state.get(key)
            if not isinstance(tensor, torch.Tensor) or tensor.shape != p.shape:
                raise ValueError("incorrect VR AdamW moment shape")


def save_head(path, model, spec, optimizer):
    state = dict(format=MODEL_FORMAT, role=spec.role, iteration=spec.iteration,
                 head=spec.architecture.descriptor(), model=model.state_dict())
    if not isinstance(optimizer, torch.optim.AdamW):
        raise ValueError("a one-pass VR head requires its AdamW state")
    state["adamw"] = optimizer.state_dict()
    torch.save(state, path)


class Fit:
    def __init__(self, spec, device, inputs, frozen, previous_adam=None, cancel=None, *, policy_clocks=None):
        spec.validate()
        self.spec, self.device, self.frozen = spec, device, frozen
        self.policy_clocks = policy_clocks
        torch.manual_seed(step_seed(spec.seed, spec.role, spec.iteration))
        self.model, self.parameters = spec.architecture.build(spec.role, device)
        if spec.league_offset and spec.iteration == 1 and spec.role == "Q":
            missing, unexpected = self.model.load_state_dict(self._frozen("Q").state_dict(), strict=False)
            if set(missing) != {"identities.weight", "roster_projection.weight", "roster_projection.bias"} or unexpected:
                raise ValueError("incompatible warm league critic")
        elif spec.iteration > 1 or spec.league_offset:
            self.model.load_state_dict(self._frozen(spec.role).state_dict())
        self.model.encoder.recompute_long_attention = device.type == "cuda"
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=spec.learning_rate,
                                           **spec.adamw.args(), foreach=False, fused=False)
        if spec.carry_adam != (previous_adam is not None):
            raise ValueError("wrong previous optimizer dependency")
        if previous_adam is not None:
            self.optimizer.load_state_dict(previous_adam)
            if spec.prior_adamw_decay:
                # The sealed transition changes only this group's decay.
                # Keep the actual moments and step from the predecessor.
                validate_adamw(self.optimizer, spec, spec.carried_steps, prior_decay=spec.prior_adamw_decay)
                self.optimizer.param_groups[0]["weight_decay"] = spec.adamw.decay
            if spec.prior_learning_rate:
                validate_adamw(self.optimizer, spec, spec.carried_steps, prior_lr=spec.prior_learning_rate)
                self.optimizer.param_groups[0]["lr"] = spec.learning_rate
        validate_adamw(self.optimizer, spec, spec.carried_steps)
        self.target_q = (deepcopy(self.model).eval().requires_grad_(False)
                         if spec.role == "Q" else None)
        self.runtime = runtime_signature(device)
        self.loss = 0.
        self.step = 0
        self.steps = spec.steps
        self.grad_norm = 0.
        self.clipped = 0
        self.epoch_plan = None
        self._one_pass(inputs, cancel)

    def _one_pass(self, inputs, cancel):
        s = self.spec
        self.batch = s.batch
        if s.role in ("R", "r"):
            self.rows = inputs
            if any(row.iteration != s.iteration for row in self.rows):
                raise ValueError("this head requires this collection's advantages only")
            self.seen = len(self.rows)
        else:
            self.rows, self.seen = inputs.q.rows, inputs.q.seen
            if s.league_offset:
                if not self.policy_clocks or set(self.policy_clocks) != set(range(1, 6)):
                    raise ValueError("incomplete league critic policy clocks")
                for agent in self.policy_clocks:
                    self._frozen(f"R:{agent}")
                    self._frozen(f"r:{agent}")
            else:
                for role in ("R", "r"):
                    self._frozen(role)
        self.examples = self.eligible = len(self.rows)
        if s.advantage_epochs:
            self.epoch_plan = plan_advantage_epochs(
                self.rows, self.batch, s.advantage_epochs, s.steps,
                step_seed(s.seed, "fresh-advantage-epochs", s.iteration), s.plan, cancel,
                tail_fifths=s.advantage_tail_fifths)
            self.selection = self.epoch_plan.sha256
            self.steps = self.epoch_plan.steps
            return
        self.order, self.selection = plan_one_pass(
            self.eligible, self.batch, s.steps, step_seed(s.seed, f"{s.role}-one-pass", s.iteration),
            s.plan)
        self.steps = (len(self.order) + self.batch - 1) // self.batch

    @property
    def sampled(self):
        if self.epoch_plan is not None:
            return self.epoch_plan.sampled
        return len(self.order)

    def adam_steps(self):
        return int(self.optimizer.state.get(self.model.head[-1].bias, {}).get("step", 0))

    def _frozen(self, role):
        model = self.frozen.get(role)
        if model is None or model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError(f"missing frozen {role} for VR fit")
        return model

    def _tensor(self, values, dtype=torch.float32):
        return torch.as_tensor(values, dtype=dtype, device=self.device)

    def _batch(self, observations, relative_actors=None):
        return collate(observations, self.device, relative_actors=relative_actors)

    def _advantage(self, rows):
        s = self.spec
        batch = self._batch([r.observation for r in rows])
        target = self._tensor([r.target for r in rows])
        if s.role == "R" and (s.iteration > 1 or s.league_offset):
            with torch.no_grad():
                target = cumulative_target(self._frozen("R")(*batch), target, batch[-1],
                                           s.iteration + s.league_offset, s.alpha)
                if s.r_target_cap:
                    target = target.clamp(-s.r_target_cap, s.r_target_cap)
        return advantage_loss(self.model(*batch), target, batch[-1])

    def _critic_targets(self, rows):
        s = self.spec
        if s.league_offset:
            return self._league_critic_targets(rows)
        target = self._tensor([r.reward for r in rows])
        # A terminal transition never enters either next-state network.
        live = [i for i, r in enumerate(rows) if r.next_q]
        if live:
            with torch.no_grad():
                indexes = self._tensor(live, torch.long)
                acting = self._batch([rows[i].next_observation for i in live])
                critic = self._batch([rows[i].next_q for i in live],
                                     relative_actors=[rows[i].next_actor for i in live])
                p = predictive_policy(self._frozen("R")(*acting), self._frozen("r")(*acting),
                                      acting[-1], s.iteration + 1, s.alpha)
                v = critic_target(target[indexes], torch.zeros_like(indexes, dtype=torch.bool),
                                  self.target_q(*critic), p, critic[-2])
                target[indexes] = v
        return target

    def _league_critic_targets(self, rows):
        # The target policy is the next actor's own frozen pair, not the
        # beneficiary's pair and never the exploratory behaviour distribution.
        target = self._tensor([r.reward for r in rows])
        live = [i for i, r in enumerate(rows) if r.next_q]
        if not live:
            return target
        with torch.no_grad():
            groups = {}
            for j, i in enumerate(live):
                r = rows[i]
                agent = (r.lineup >> (3 * r.next_actor)) & 7
                groups.setdefault(agent, []).append(j)
            next_batch = self._league_q_batch(rows, live, next_=True)
            q = self.target_q(*next_batch)
            for agent, positions in groups.items():
                ids = [live[j] for j in positions]
                acting = self._batch([rows[i].next_observation for i in ids])
                p = predictive_policy(self._frozen(f"R:{agent}")(*acting), self._frozen(f"r:{agent}")(*acting),
                                      acting[-1], self.policy_clocks[agent], self.spec.alpha)
                idx = self._tensor(ids, torch.long)
                loc = self._tensor(positions, torch.long)
                target[idx] = critic_target(target[idx], torch.zeros_like(idx, dtype=torch.bool),
                                            q[loc], p, next_batch[4][loc])
        return target

    def _league_q_batch(self, rows, indices, *, next_=False):
        data = [rows[i].next_q if next_ else rows[i].q for i in indices]
        actors = [rows[i].next_actor if next_ else rows[i].actor for i in indices]
        return (*self._batch(data, relative_actors=actors),
                self._tensor([rows[i].lineup for i in indices], torch.long))

    def _critic(self, rows):
        batch = (self._league_q_batch(rows, range(len(rows))) if self.spec.league_offset else
                 self._batch([r.q for r in rows], relative_actors=[r.actor for r in rows]))
        target = self._critic_targets(rows)
        return critic_loss(self.model(*batch), self._tensor([r.action for r in rows], torch.long), target)

    def advance(self, cancel=None):
        s = self.spec
        if self.step >= self.steps:
            raise ValueError("VR fit already complete")
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        if self.epoch_plan is not None:
            rows, objective = [self.rows[i] for i in self.epoch_plan.indices(self.step)], self._advantage
        else:
            start = self.step * self.batch
            indices = self.order[start:start + self.batch]
            rows = [self.rows[i] for i in indices]
            objective = self._critic
        self.actual_batch = len(rows)
        ensure_active(cancel)
        loss = objective(rows)
        loss.backward()
        self.loss = float(loss.detach())
        if not math.isfinite(self.loss):
            raise FloatingPointError("nonfinite VR loss")
        ensure_active(cancel)
        self.grad_norm = float(torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), s.adamw.max_norm, error_if_nonfinite=True, foreach=False))
        self.clipped += self.grad_norm > s.adamw.max_norm
        self.optimizer.step()
        self.step += 1
        if self.target_q is not None and self.step % Q_TARGET_INTERVAL == 0:
            self.target_q.load_state_dict(self.model.state_dict())
        return self.loss

    def checkpoint(self, path):
        if self.step < 1:
            raise ValueError("no optimizer step to checkpoint")
        state = dict(format=CHECKPOINT_FORMAT, spec=self.spec.checkpoint_spec(), runtime=self.runtime,
                        step=self.step, loss=self.loss, selection=self.selection,
                        model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
                        cpu_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None)
        if self.target_q is not None:
            state["target_q"] = self.target_q.state_dict()
        state.update(grad_norm=self.grad_norm, clipped=self.clipped)
        torch.save(state, path)

    def restore(self, path, step):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (self.step != 0 or not 1 <= step <= self.steps
                or (state["format"], state["spec"], state["runtime"], state["selection"], state["step"])
                != (CHECKPOINT_FORMAT, self.spec.checkpoint_spec(), self.runtime, self.selection, step)
                or not math.isfinite(state["loss"])
                or (self.target_q is not None) != ("target_q" in state)):
            raise ValueError("VR optimizer state does not match the exact fit and runtime")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        validate_adamw(self.optimizer, self.spec, self.spec.carried_steps + step)
        self.grad_norm, self.clipped = state["grad_norm"], state["clipped"]
        if not math.isfinite(self.grad_norm) or not 0 <= self.clipped <= step:
            raise ValueError("invalid VR clipping counters")
        if self.target_q is not None:
            self.target_q.load_state_dict(state["target_q"])
        torch.set_rng_state(state["cpu_rng"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], self.device)
        self.step, self.loss = step, state["loss"]

    def run(self, on_checkpoint, on_step, cancel=None):
        while self.step < self.steps:
            ensure_active(cancel)
            self.advance(cancel)
            on_step(self.step, self.steps, self.loss)
            if self.spec.checkpoint_every and self.step % self.spec.checkpoint_every == 0:
                ensure_active(cancel)
                on_checkpoint(self)
        ensure_active(cancel)
