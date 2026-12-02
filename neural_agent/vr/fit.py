"""Fit one head against an immutable iteration plan, with exact restart."""

from copy import deepcopy
from dataclasses import asdict, dataclass
import math
import os
import platform
import random

import torch

from ..cancellation import ensure_active
from .buffers import StrategyBatches, step_seed
from .losses import (advantage_loss, average_policy_loss, critic_loss, critic_target,
                     cumulative_target, predictive_policy)
from .pi_replay import PolicyRows
from .networks import ReleasePolicy, build_head
from .observations import collate
from .replay import plan_advantage, plan_advantage_rows


MODEL_FORMAT = "pokerlab-vr-head-v1"
CHECKPOINT_FORMAT = "pokerlab-vr-fit-state-v1"
POLICY_FORMAT = "pokerlab-vr-policy-v1"
Q_TARGET_INTERVAL = 50


@dataclass(frozen=True)
class Head:
    width: int
    blocks: int
    ffn: int
    min_parameters: int
    max_parameters: int

    def build(self, role, device):
        model, count = build_head(role, **asdict(self))
        return model.to(device), count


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
    cold_start: bool = False
    reference_fit: bool = False
    carry_adam: bool = False
    advantage_prefix_steps: int = 0

    def validate(self):
        if (self.role not in ("R", "r", "Q", "Pi") or self.iteration < 1
                or not isinstance(self.plan, str) or not re_sha256(self.plan)
                or not 0 <= self.seed < 1 << 64 or min(self.steps, self.batch) < 1
                or self.checkpoint_every < 0 or not 0 <= self.microbatch <= self.batch
                or self.cold_start and self.role != "Pi"
                or self.carry_adam and (not self.reference_fit or self.role != "R" or self.iteration < 2)
                or not 0 <= self.advantage_prefix_steps < self.steps
                or self.advantage_prefix_steps and (self.role != "r" or not self.microbatch)
                or not all(math.isfinite(x) and x > 0 for x in (self.learning_rate, self.alpha, self.gamma))):
            raise ValueError("invalid VR fit descriptor")

    def checkpoint_spec(self):
        data = asdict(self)
        if not self.microbatch:
            # Keep committed v1 iteration and optimizer descriptors readable.
            del data["microbatch"]
        for field in ("cold_start", "reference_fit", "carry_adam", "advantage_prefix_steps"):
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
            MODEL_FORMAT, role, iteration, asdict(architecture)):
        raise ValueError("VR weights do not match the requested role, iteration or head")
    return state


def load_head(path, role, iteration, architecture, device):
    state = _read_head(path, role, iteration, architecture)
    model, _ = architecture.build(role, device)
    model.load_state_dict(state["model"])
    return model.eval().requires_grad_(False)


def load_r_adam(path, iteration, architecture):
    state = _read_head(path, "R", iteration, architecture)
    adam = state.get("adam")
    if not adam or not adam["state"] or len(adam["param_groups"]) != 1:
        raise ValueError("previous R has no committed Adam moments")
    group = adam["param_groups"][0]
    if (group["betas"], group["eps"], group["weight_decay"], group["amsgrad"],
            group.get("decoupled_weight_decay", False)) != ((.9, .999), 1e-8, 0, False, False):
        raise ValueError("previous R has an incompatible optimizer")
    return adam


def save_head(path, model, spec, optimizer=None):
    state = dict(format=MODEL_FORMAT, role=spec.role, iteration=spec.iteration,
                 head=asdict(spec.architecture), model=model.state_dict())
    if spec.reference_fit and spec.role == "R":
        if not isinstance(optimizer, torch.optim.Adam):
            raise ValueError("a reference R archive requires its Adam state")
        state["adam"] = optimizer.state_dict()
    torch.save(state, path)


def release_policy(path, model, iteration):
    # Scripting (not tracing) preserves dynamic history and batch dimensions.
    graph = torch.jit.script(ReleasePolicy(model.eval().cpu()))
    torch.jit.save(graph, path, _extra_files={
        "pokerlab.json": f'{{"format":"{POLICY_FORMAT}","observation":"obs-v2:grid-v1",'
                         f'"output":"masked-probabilities:f32[B,6]","iteration":{iteration}}}',
    })


class Fit:
    def __init__(self, spec, device, inputs, frozen, previous_adam=None):
        spec.validate()
        self.spec, self.device, self.frozen = spec, device, frozen
        torch.manual_seed(step_seed(spec.seed, spec.role, spec.iteration))
        self.model, self.parameters = spec.architecture.build(spec.role, device)
        if spec.iteration > 1 and spec.role in ("R", "Q", "Pi") and not spec.cold_start:
            self.model.load_state_dict(self._frozen(spec.role).state_dict())
        if spec.reference_fit:
            self.model.encoder.recompute_long_attention = device.type == "cuda"
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=spec.learning_rate,
                                              betas=(.9, .999), eps=1e-8, weight_decay=0.,
                                              amsgrad=False, foreach=False, fused=False)
        else:
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=spec.learning_rate, foreach=False, fused=False)
        if spec.carry_adam != (previous_adam is not None):
            raise ValueError("wrong previous R optimizer dependency")
        if previous_adam is not None:
            self.optimizer.load_state_dict(previous_adam)
            self.optimizer.param_groups[0]["lr"] = spec.learning_rate
        self.target_q = (deepcopy(self.model).eval().requires_grad_(False)
                         if spec.reference_fit and spec.role == "Q" else None)
        self.runtime = runtime_signature(device)
        self.loss = 0.
        self.step = 0
        self.selection = self.prefix_selection = ""
        if spec.role in ("R", "r"):
            seed = step_seed(spec.seed, "advantage", spec.iteration)
            if spec.microbatch:
                self.adv = plan_advantage_rows(inputs, spec.steps, spec.batch, seed, spec.advantage_prefix_steps)
                self.prefix_selection = self.adv.prefix_sha256
            else:
                self.adv = plan_advantage(inputs, spec.steps, spec.batch, seed)
            self.selection, self.batch, self.examples, self.seen = (
                self.adv.sha256, self.adv.batch_size, len(self.adv.rows), self.adv.seen)
        else:
            partitioned = isinstance(inputs, PolicyRows)
            if partitioned and spec.role != "Pi":
                raise ValueError("a Π replay bundle cannot fit another role")
            store = None if partitioned else inputs.q if spec.role == "Q" else inputs.pi
            self.rows = inputs if partitioned else store.rows
            if not len(self.rows):
                raise ValueError(f"{spec.role} cannot fit an empty buffer")
            self.pi = (StrategyBatches(self.rows, inputs.observations(), inputs.correction) if partitioned
                       else StrategyBatches(self.rows) if spec.role == "Pi" else None)
            self.examples, self.seen = len(self.rows), inputs.seen if partitioned else store.seen
            available = len(self.pi.groups) if self.pi is not None else self.examples
            if spec.microbatch and available < spec.batch:
                raise ValueError(f"{spec.role} has {available} replay candidates for a requested batch of {spec.batch}")
            self.batch = min(spec.batch, available)
            if spec.role == "Q" and (spec.iteration > 1 or self.target_q is not None):
                for role in ("R", "r"):
                    self._frozen(role)

    def _frozen(self, role):
        model = self.frozen.get(role)
        if model is None or model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError(f"missing frozen {role} for VR fit")
        return model

    def _tensor(self, values, dtype=torch.float32):
        return torch.as_tensor(values, dtype=dtype, device=self.device)

    def _batch(self, observations, relative_actors=None):
        return collate(observations, self.device, relative_actors=relative_actors)

    def _advantage(self, rows, _):
        s = self.spec
        batch = self._batch([r.observation for r in rows])
        target = self._tensor([r.target for r in rows])
        if s.role == "R" and s.iteration > 1:
            with torch.no_grad():
                target = cumulative_target(self._frozen("R")(*batch), target, batch[-1], s.iteration, s.alpha)
        counts = None if self.adv.normalizer is None else self._tensor([r.count for r in rows])
        return advantage_loss(self.model(*batch), target, batch[-1], counts, self.adv.normalizer)

    def _critic_targets(self, rows):
        s = self.spec
        target = self._tensor([r.reward for r in rows])
        # A terminal transition never enters either next-state network.
        live = [i for i, r in enumerate(rows) if r.next_q]
        if live and (s.iteration > 1 or self.target_q is not None):
            with torch.no_grad():
                indexes = self._tensor(live, torch.long)
                acting = self._batch([rows[i].next_observation for i in live])
                critic = self._batch([rows[i].next_q for i in live],
                                     relative_actors=[rows[i].next_actor for i in live])
                critic_model = self.target_q if self.target_q is not None else self._frozen("Q")
                policy_iteration = s.iteration + int(self.target_q is not None)
                p = predictive_policy(self._frozen("R")(*acting), self._frozen("r")(*acting),
                                      acting[-1], policy_iteration, s.alpha)
                v = critic_target(target[indexes], torch.zeros_like(indexes, dtype=torch.bool),
                                  critic_model(*critic), p, critic[-2])
                target[indexes] = v
        return target

    def _critic(self, rows, _):
        batch = self._batch([r.q for r in rows], relative_actors=[r.actor for r in rows])
        target = self._critic_targets(rows)
        return critic_loss(self.model(*batch), self._tensor([r.action for r in rows], torch.long), target)

    def _strategy(self, rows, weights):
        s = self.spec
        batch = self._batch([r.observation for r in rows])
        return average_policy_loss(self.model(*batch), self._tensor([r.target for r in rows]), batch[-1],
                                   self._tensor([r.iteration for r in rows]), s.iteration, s.gamma,
                                   self._tensor(weights))

    def advance(self, cancel=None):
        s = self.spec
        if self.step >= s.steps:
            raise ValueError("VR fit already complete")
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        rng = random.Random(step_seed(s.seed, f"{s.role}-batch-{s.iteration}", self.step))
        weights = None
        if s.role in ("R", "r"):
            rows, objective = self.adv.batch(self.step), self._advantage
        elif s.role == "Q":
            rows = [self.rows[i] for i in rng.sample(range(self.examples), self.batch)]
            objective = self._critic
        else:
            rows, weights = self.pi.batch(rng, self.batch)
            objective = self._strategy

        # Sample only once per logical batch. Each objective returns a mean
        # for its slice; weight by its share of rows before accumulating.
        count = len(rows)
        total = None
        micro = s.microbatch or count
        for start in range(0, count, micro):
            ensure_active(cancel)
            end = min(start + micro, count)
            loss = objective(rows[start:end], None if weights is None else weights[start:end])
            if end - start != count:
                loss = loss * ((end - start) / count)
            loss.backward()
            total = loss.detach() if total is None else total + loss.detach()
        self.loss = float(total)
        if not math.isfinite(self.loss):
            raise FloatingPointError("nonfinite VR loss")
        ensure_active(cancel)
        if s.reference_fit:
            torch.nn.utils.get_total_norm(
                [p.grad for p in self.model.parameters() if p.grad is not None],
                error_if_nonfinite=True, foreach=False)
        else:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10., error_if_nonfinite=True, foreach=False)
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
        torch.save(state, path)

    def restore(self, path, step):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (self.step != 0 or not 1 <= step <= self.spec.steps
                or (state["format"], state["spec"], state["runtime"], state["selection"], state["step"])
                != (CHECKPOINT_FORMAT, self.spec.checkpoint_spec(), self.runtime, self.selection, step)
                or not math.isfinite(state["loss"])
                or (self.target_q is not None) != ("target_q" in state)):
            raise ValueError("VR optimizer state does not match the exact fit and runtime")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        if self.target_q is not None:
            self.target_q.load_state_dict(state["target_q"])
        torch.set_rng_state(state["cpu_rng"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], self.device)
        self.step, self.loss = step, state["loss"]

    def run(self, on_checkpoint, on_step, cancel=None):
        while self.step < self.spec.steps:
            ensure_active(cancel)
            self.advance(cancel)
            on_step(self.step, self.spec.steps, self.loss)
            if self.spec.checkpoint_every and self.step % self.spec.checkpoint_every == 0:
                ensure_active(cancel)
                on_checkpoint(self)
        ensure_active(cancel)
