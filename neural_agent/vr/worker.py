"""Dedicated VR GPU worker. Its only artifact access is via signed links."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import ipaddress
import json
import logging
from pathlib import Path
from queue import SimpleQueue
import tempfile
from threading import Event

import grpc
import torch

from ..artifacts import ArtifactCache, ArtifactTransferError, digest, upload
from ..cancellation import JobCancelled, ensure_active
from ..proto.lab_pb2 import Observation
from . import vr_pb2 as pb
from .buffers import Advantage, Buffers, Reservoir, Ring, load_buffers, save_buffers
from .dataset import LEAGUE_SHARD, iter_shard, seats
from .fit import (AdamWSettings, Fit, Head, Q_TARGET_INTERVAL, Spec, configure_device, load_adamw, load_head, load_r_adam,
                  release_policy, save_head)
from .losses import predictive_scores
from .pi_replay import delta, load_bundle, load_recent, write_part
from .networks import ReleasePolicy
from .observations import collate


PROTOCOL = "pokerlab-vr-deep-pdcfr-3p-v1"
METHOD = "/pokerlab.vr.v1.Worker/Connect"
INFERENCE_WIDTH = 32


def _head(shape):
    return Head(shape.width, shape.blocks, shape.ffn, shape.min_parameters, shape.max_parameters, shape.lineup)


def _key(role, agent):
    return f"{role}:{agent}" if agent else role


class Worker:
    def __init__(self, device, scratch, cancel, audit_only=False):
        self.device = device
        self.scratch, self.cancel = Path(scratch), cancel
        self.cache = ArtifactCache(scratch, 2 << 30)
        self.models, self.iteration = {}, 0
        self.audit_only = audit_only
        self.audit_heads = {}
        self.league_offset = 0
        self.policy_clocks = {}
        self.lineup_q = False

    def _models(self, weights, roles, iteration=None):
        expected = dict.fromkeys(roles, iteration) if iteration is not None else roles
        got = {}
        for w in weights:
            if w.role in got or expected.get(w.role) != w.iteration:
                raise ValueError("unexpected frozen VR weight receipt")
            with self.cache.fetch(w.file, cancel=self.cancel) as path:
                got[w.role] = load_head(path, w.role, w.iteration, _head(w.shape), self.device)
        if set(got) != set(expected):
            raise ValueError("incomplete frozen VR weight set")
        return got

    def _league_models(self, weights, iteration, offset, fit_role=None, agent=0):
        tagged = {_key(w.role, w.agent): w for w in weights}
        prev = iteration - 1 if iteration > 1 else offset
        if fit_role in ("R", "r"):
            expected = {_key(fit_role, agent): prev}
        else:
            live = iteration if fit_role == "Q" else prev
            expected = {"Q": prev}
            for identity in range(1, 6):
                archived = tagged.get(_key("R", identity))
                for role in ("R", "r"):
                    key = _key(role, identity)
                    expected[key] = live if identity <= 3 else archived.iteration if archived else -1
        if (len(tagged) != len(weights) or tagged.keys() != expected.keys()
                or any(w.iteration < 1 or w.iteration != expected[k] or w.shape.lineup != (k == "Q" and iteration > 1)
                       for k, w in tagged.items())):
            raise ValueError("unexpected league weight dependencies")
        models, clocks = {}, {}
        for key, w in tagged.items():
            with self.cache.fetch(w.file, cancel=self.cancel) as path:
                models[key] = load_head(path, w.role, w.iteration, _head(w.shape), self.device)
            if w.agent:
                clocks[w.agent] = (offset + iteration + int(fit_role == "Q")
                                   if w.agent <= 3 else w.iteration + 1)
        if fit_role in ("R", "r"):
            models[fit_role] = models.pop(_key(fit_role, agent))
        return models, clocks

    def freeze(self, job):
        if job.iteration < 1:
            raise ValueError("invalid collection boundary")
        roles = () if job.iteration == 1 else ("R", "r", "Q")
        self.models.clear()
        self.league_offset = job.league_offset
        if self.league_offset:
            self.models, self.policy_clocks = self._league_models(job.weights, job.iteration, self.league_offset)
            self.lineup_q = job.iteration > 1
        else:
            self.models = self._models(job.weights, roles, job.iteration - 1)
        self.iteration = job.iteration
        return pb.Result()

    @torch.inference_mode()
    def infer(self, job):
        data, actors = job.observations, job.relative_actors
        roles = set(self.models) if self.audit_only else ("predictive", "Q")
        raw_head = ({"cumulative-raw": "R", "instant-raw": "r"}.get(job.role)
                    if self.audit_only and self.audit_heads else None)
        head_role = bool(self.audit_heads) and (raw_head is not None or job.role in ("r-only", "r-plus-r"))
        if (self.iteration == 0 or not head_role and job.role not in roles or not 1 <= len(data) <= 1024
                or (len(actors) != len(data) if job.role == "Q" else bool(actors))):
            raise ValueError("invalid VR inference request")
        league = not self.audit_only and self.league_offset
        if league:
            if (job.role == "Q" and (job.agent or len(job.lineups) != len(data) or any(
                    not 0 < lineup < 512 or a not in range(3) or max(seats(lineup)) > 5 or not seats(lineup)[a]
                    for lineup, a in zip(job.lineups, actors)))
                    or job.role == "predictive" and (job.agent not in self.policy_clocks or job.lineups)):
                raise ValueError("invalid league inference context")
        elif job.agent or job.lineups:
            raise ValueError("unexpected league inference context")
        if not self.audit_only and not league and self.iteration == 1:
            return pb.Predictions(rows=[pb.Values(slots=[0.] * 6) for _ in data])
        groups = defaultdict(list)
        for i, raw in enumerate(data):
            tokens = len(Observation.FromString(raw).history) // 6
            if tokens > 512:
                raise ValueError("VR inference history exceeds its maximum")
            capacity = 0 if not tokens else max(4, 1 << (tokens - 1).bit_length())
            groups[capacity].append(i)
        out = [None] * len(data)
        for history, entries in groups.items():
            for start in range(0, len(entries), INFERENCE_WIDTH):
                ensure_active(self.cancel)
                chunk = entries[start:start + INFERENCE_WIDTH]
                # Constant kernel shapes per history bucket, regardless of
                # which roots arrived together or which cache hits occurred.
                idxs = chunk + [chunk[-1]] * (INFERENCE_WIDTH - len(chunk))
                batch = collate([data[i] for i in idxs], self.device, history_capacity=history,
                                relative_actors=[actors[i] for i in idxs] if actors else None)
                if raw_head is not None:
                    val = self.audit_heads[raw_head](*batch)
                elif head_role:
                    prior = self.audit_heads["R"](*batch)
                    instant = (self.audit_heads["r"](*batch) if job.role == "r-plus-r"
                               else torch.zeros_like(prior))
                    val = predictive_scores(prior, instant, batch[-1], self.iteration, job.alpha)
                elif self.audit_only:
                    val = self.models[job.role](*batch)
                    val = val.double()
                    val = val / val.sum(dim=-1, keepdim=True)
                elif job.role == "Q":
                    if league and self.lineup_q:
                        batch = (*batch, torch.tensor([job.lineups[i] for i in idxs], device=self.device))
                    val = self.models["Q"](*batch)
                else:
                    val = predictive_scores(self.models[_key("R", job.agent)](*batch),
                                            self.models[_key("r", job.agent)](*batch), batch[-1],
                                            self.policy_clocks[job.agent] if league else self.iteration, job.alpha)
                for i, row in zip(chunk, val[:len(chunk)].tolist()):
                    out[i] = pb.Values(slots=row)
        return pb.Predictions(rows=out)

    def _rows(self, shards, iteration, episodes, league=False):
        first = 0
        if episodes < 1:
            raise ValueError("VR job requires a positive episode count")
        for shard in shards:
            receipt = json.loads(shard.receipt)
            if ((receipt["sha256"], receipt["bytes"], receipt["first"])
                    != (shard.file.sha256, shard.file.size, first)
                    or (receipt["protocol"] == LEAGUE_SHARD.decode()) != league):
                raise ValueError("VR signed shard differs from its ordered receipt")
            with self.cache.fetch(shard.file, cancel=self.cancel) as path:
                yield from iter_shard(path, iteration, receipt, self.cancel)
            first += receipt["episodes"]
        if first != episodes:
            raise ValueError("VR shard set does not cover the planned episodes")

    @contextmanager
    def _artifact(self, suffix):
        with tempfile.TemporaryDirectory(prefix="write-", dir=self.scratch) as root:
            yield Path(root, suffix)

    def _upload(self, path, url):
        sha = digest(path, self.cancel)
        upload(path, url, self.cancel, attempts=3)
        return sha

    def prepare(self, job):
        if job.iteration < 1 or (job.iteration > 1) != job.HasField("previous"):
            raise ValueError("incorrect previous VR buffer dependency")
        caps = job.q_capacity, job.pi_capacity
        adv = job.advantage_capacity
        if adv and (not job.q_only or not job.fifo_q):
            raise ValueError("advantage replay requires split Π and a FIFO critic")
        if job.iteration == 1:
            buffers = Buffers.empty(*caps, advantage_capacity=adv)
        else:
            with self.cache.fetch(job.previous, cancel=self.cancel) as path:
                previous = (job.q_capacity, job.previous_pi_capacity) if job.q_only else caps
                buffers = load_buffers(path, job.iteration - 1, previous,
                                       ("q", "advantage") if job.q_only else ("q", "pi"), self.cancel,
                                       advantage_capacity=adv, league=job.league)
                if job.q_only:
                    buffers.pi = Reservoir(job.pi_capacity)
        buffers.set_q_mode(job.fifo_q)
        buffers.update(job.iteration, job.seed, self._rows(job.shards, job.iteration, job.episodes, job.league),
                       self.cancel, q_only=job.q_only)
        with self._artifact("buffers.parquet") as path:
            save_buffers(path, buffers, self.cancel, league=job.league)
            return pb.Result(sha256=self._upload(path, job.upload),
                             q_seen=buffers.q.seen, pi_seen=buffers.pi.seen,
                             advantage_seen=buffers.advantage.seen if adv else 0)

    def prepare_pi(self, job):
        if not job.compact and job.previous or job.compact and not job.previous:
            raise ValueError("invalid VR Π compaction dependencies")
        t, cap, prior = job.iteration, job.capacity, job.previous_seen
        seen, changes = delta(self._rows(job.shards, t, job.episodes, job.league), t, job.seed,
                              cap, prior, self.cancel)
        with self._artifact("pi.parquet") as path:
            if job.compact:
                # Consume the signed parts serially so the scratch cache can
                # continue evicting files that are no longer in use.
                def parts():
                    for link in job.previous:
                        with self.cache.fetch(link, cancel=self.cancel) as old:
                            yield old
                rows = load_recent(parts(), cap, prior, t - 1, self.cancel, size=min(cap, seen))
                for slot, row in changes.items():
                    rows.put(slot, row)
                write_part(path, rows, range(len(rows)), t, cap, 0, seen, True, self.cancel, league=job.league)
            else:
                write_part(path, changes, sorted(changes), t, cap, prior, seen, False, self.cancel, league=job.league)
            return pb.Result(sha256=self._upload(path, job.upload), pi_seen=seen)

    def fit(self, job, on_checkpoint, on_step):
        w = job.output
        opt = job.adamw
        adamw = (AdamWSettings(opt.beta1, opt.beta2, opt.epsilon, opt.decay, opt.max_norm)
                 if job.HasField("adamw") else None)
        spec = Spec(w.role, w.iteration, job.plan, _head(w.shape), job.seed, job.steps, job.batch,
                     job.learning_rate, job.alpha, job.gamma, job.checkpoint_every, job.microbatch,
                     job.cold_start, job.reference_fit, job.carry_adam, job.advantage_prefix_steps,
                     job.one_pass, adamw, job.carried_steps, job.advantage_epochs, job.league_offset,
                     job.advantage_tail_fifths, r_target_cap=job.r_target_cap,
                     prior_adamw_decay=job.prior_adamw_decay)
        spec.validate()
        adv_capacity = job.advantage_capacity
        fresh_advantage = w.role == "r" or w.role == "R" and (not spec.one_pass or spec.advantage_epochs)
        if (adv_capacity < 0 or adv_capacity and (not spec.one_pass or fresh_advantage or w.role not in ("R", "Q"))
                or w.role == "R" and not fresh_advantage and not adv_capacity):
            raise ValueError("incorrect advantage replay descriptor")
        self.models.clear()  # Collection weights are not active during fits.
        self.iteration = 0
        roles = ({"R": ("R",), "r": (), "Q": ("R", "r", "Q"), "Pi": ("Pi",)}[w.role]
                 if w.iteration > 1 and not spec.cold_start else ())
        expected = dict.fromkeys(roles, w.iteration - 1)
        if spec.carry_adam:
            expected[w.role] = w.iteration - 1
        if spec.reference_fit and w.role == "Q":
            expected.update(R=w.iteration, r=w.iteration)
        clocks = None
        if spec.league_offset:
            if (w.role == "Q" and w.agent or w.role in ("R", "r") and w.agent not in (1, 2, 3)
                    or w.role not in ("R", "r", "Q")):
                raise ValueError("invalid league fit identity")
            frozen, clocks = self._league_models(job.frozen, w.iteration, spec.league_offset, w.role, w.agent)
        else:
            frozen = self._models(job.frozen, expected)
        adam = None
        if spec.carry_adam:
            previous = next(x for x in job.frozen if x.role == w.role)
            with self.cache.fetch(previous.file, cancel=self.cancel) as path:
                adam = (load_adamw(path, spec) if spec.one_pass
                        else load_r_adam(path, w.iteration - 1, spec.architecture))
        if fresh_advantage:
            if job.HasField("buffers"):
                raise ValueError("this head must use only this iteration's raw advantages")
            inputs = (a for a, transition in self._rows(job.shards, w.iteration, job.episodes, bool(spec.league_offset))
                      if isinstance(a, tuple) and (not spec.league_offset or (transition.lineup & 7) == w.agent))
            if spec.one_pass:
                inputs = [Advantage(*a, w.iteration) for a in inputs]
        else:
            if job.shards or job.episodes:
                raise ValueError("Q/Pi must use the sealed bounded buffer")
            with self.cache.fetch(job.buffers, cancel=self.cancel) as path:
                if job.partitioned_pi and w.role == "Pi":
                    inputs = load_bundle(path, w.iteration, job.pi_capacity, self.cancel)
                else:
                    role = "advantage" if w.role == "R" else w.role.lower()
                    inputs = load_buffers(path, w.iteration, (job.q_capacity, job.pi_capacity),
                                            (role,), self.cancel, advantage_capacity=adv_capacity, league=bool(spec.league_offset))
            if w.role == "R":
                inputs = inputs.advantage.rows
            if w.role == "Q" and spec.reference_fit != isinstance(inputs.q, Ring):
                raise ValueError("Q replay mode differs from the frozen fit")
        fit = Fit(spec, self.device, inputs, frozen, adam, self.cancel, policy_clocks=clocks)
        if job.resume_step:
            with self.cache.fetch(job.resume_checkpoint, retain=False, cancel=self.cancel) as path:
                fit.restore(path, job.resume_step)
        elif job.HasField("resume_checkpoint"):
            raise ValueError("unexpected VR fit checkpoint")

        def checkpoint(state):
            with self._artifact("optimizer.pt") as path:
                state.checkpoint(path)
                on_checkpoint(state.step, self._upload(path, job.checkpoint_upload))

        def progress(step, steps, loss):
            batch = fit.actual_batch if spec.one_pass else fit.batch
            on_step(step, steps, loss, batch, batch if spec.one_pass else spec.microbatch, fit.grad_norm, fit.clipped)

        fit.run(checkpoint, progress, self.cancel)
        with self._artifact("weights.pt") as path:
            save_head(path, fit.model, spec, fit.optimizer)
            sha = self._upload(path, job.upload)
        adam_steps = fit.adam_steps() if spec.reference_fit else 0
        return pb.Result(sha256=sha, steps=fit.step, batch=fit.batch, examples=fit.examples,
                         seen=fit.seen, parameters=fit.parameters, loss=fit.loss,
                         selection_sha256=fit.selection, resumed=job.resume_step, microbatch=spec.microbatch,
                         sampled=fit.sampled if spec.microbatch else 0,
                         adam_steps=adam_steps, target_syncs=fit.step // Q_TARGET_INTERVAL if fit.target_q is not None else 0,
                         advantage_prefix_sha256=fit.prefix_selection,
                         advantage_epoch_sha256=fit.epoch_plan.epoch_sha256 if fit.epoch_plan is not None else (),
                         advantage_epoch_prefix_sha256=fit.epoch_plan.prefix_sha256 if fit.epoch_plan is not None else (),
                         eligible=fit.eligible if spec.one_pass else 0, grad_norm=fit.grad_norm, clipped=fit.clipped)

    def release(self, job):
        model = self._models((job.pi,), ("Pi",), job.pi.iteration)["Pi"]
        with self._artifact("policy.pt") as path:
            release_policy(path, model, job.pi.iteration)
            return pb.Result(sha256=self._upload(path, job.upload))


    def audit_load(self, job):
        self.models.clear()
        self.audit_heads.clear()
        self.iteration = 0
        if job.advantage_heads:
            if job.HasField("candidate") or job.HasField("candidate_weights") or len(job.advantage_heads) != 2:
                raise ValueError("invalid VR audit head set")
            t = job.advantage_heads[0].iteration
            if t < 1:
                raise ValueError("invalid VR audit head iteration")
            self.audit_heads = self._models(job.advantage_heads, ("R", "r"), t)
        if job.HasField("candidate_weights"):
            if job.HasField("candidate") or job.candidate_weights.iteration < 1:
                raise ValueError("invalid VR candidate weight receipt")
            model = self._models((job.candidate_weights,), ("Pi",), job.candidate_weights.iteration)["Pi"]
            self.models["candidate"] = torch.jit.script(ReleasePolicy(model).eval())
        for role in ("candidate", "reference"):
            if not job.HasField(role):
                continue
            with self.cache.fetch(getattr(job, role), cancel=self.cancel) as path:
                extra = {"pokerlab.json": b""}
                model = torch.jit.load(path, map_location=self.device, _extra_files=extra).eval()
                manifest = json.loads(extra["pokerlab.json"])
                if (manifest["format"] != "pokerlab-vr-policy-v1"
                        or manifest["observation"] != "obs-v2:grid-v1"
                        or manifest["output"] != "masked-probabilities:f32[B,6]"):
                    raise ValueError("artifact is not a portable VR strategy")
                self.models[role] = model
        if "candidate" not in self.models and not self.audit_heads:
            raise ValueError("audit requires a sealed candidate")
        if job.policy_iteration and (not self.audit_heads or job.policy_iteration <= t):
            raise ValueError("invalid league audit clock")
        self.iteration = (job.policy_iteration or t + 1) if self.audit_heads else 1
        return pb.Result()


def connect(channel, device, root, audit_only=False):
    events, cancel = SimpleQueue(), Event()
    events.put(pb.Event(ready=PROTOCOL + ("-audit" if audit_only else ""),
                        supports_logical_batch=not audit_only, supports_cold_start=not audit_only,
                        supports_reference_fit=not audit_only, supports_partitioned_pi=not audit_only,
                        supports_advantage_prefix=not audit_only, supports_one_pass=not audit_only,
                         supports_advantage_epochs=not audit_only, supports_league=not audit_only,
                         supports_advantage_tail=not audit_only, supports_r_target_cap=not audit_only,
                         supports_adamw_decay_transition=not audit_only))
    stream_rpc = channel.stream_stream(METHOD, request_serializer=pb.Event.SerializeToString,
                                       response_deserializer=pb.Request.FromString)
    call = stream_rpc(iter(events.get, None))
    call.add_callback(cancel.set)
    try:
        with tempfile.TemporaryDirectory(prefix="pokerlab-vr-", dir=root) as scratch:
            worker = Worker(device, scratch, cancel, audit_only)
            for req in call:
                ensure_active(cancel)
                if not req.id or req.WhichOneof("job") in (None, "ack"):
                    raise ValueError("unexpected VR request")
                try:
                    kind = req.WhichOneof("job")
                    if (audit_only and kind not in ("audit_load", "infer")) or (not audit_only and kind == "audit_load"):
                        raise ValueError("incorrect command for this VR worker mode")
                    if kind == "fit":
                        def checkpoint(step, sha):
                            events.put(pb.Event(id=req.id, checkpoint=pb.Checkpoint(step=step, sha256=sha)))
                            ack = next(call)
                            if ack.id != req.id or ack.WhichOneof("job") != "ack" or ack.ack != step:
                                raise ValueError("mismatched VR checkpoint acknowledgment")

                        def progress(step, total, loss, batch, microbatch, grad_norm, clipped):
                            if req.fit.one_pass or step == 1 or step == total or step % 50 == 0:
                                events.put(pb.Event(id=req.id, progress=pb.Progress(
                                    step=step, steps=total, loss=loss, batch=batch, microbatch=microbatch,
                                    grad_norm=grad_norm, clipped=clipped)))

                        result = worker.fit(req.fit, checkpoint, progress)
                    else:
                        result = getattr(worker, kind)(getattr(req, kind))
                    field = "predictions" if kind == "infer" else "result"
                    events.put(pb.Event(id=req.id, **{field: result}))
                except (JobCancelled, grpc.RpcError):
                    raise
                except Exception as exc:
                    # Preserve useful schema/model diagnostics without emitting
                    # arbitrary transport errors or request content (signed links).
                    safe_error = isinstance(exc, (ValueError, FloatingPointError, ArtifactTransferError))
                    message = str(exc) if safe_error and "://" not in str(exc) else type(exc).__name__
                    logging.warning("VR %s: %s", kind, message[:512])
                    events.put(pb.Event(id=req.id, error=message[:512] or "VR worker error"))
    finally:
        cancel.set()
        events.put(None)
        call.cancel()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--api", required=True, help="VR broker host:port")
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--scratch", help="worker-private temp directory")
    p.add_argument("--audit-only", action="store_true", help="read-only snapshot evaluator; accepts no fits or uploads")
    p.add_argument("--tls-ca", type=Path)
    p.add_argument("--tls-cert", type=Path)
    p.add_argument("--tls-key", type=Path)
    args = p.parse_args()
    host, sep, port = args.api.rpartition(":")
    if not sep or not host or not port.isascii() or not port.isdigit() or not 1 <= int(port) <= 65535:
        p.error("--api must be host:port")
    opts = [("grpc.max_send_message_length", 16 << 20), ("grpc.max_receive_message_length", 16 << 20)]
    if args.tls_ca and args.tls_cert and args.tls_key:
        creds = grpc.ssl_channel_credentials(args.tls_ca.read_bytes(), args.tls_key.read_bytes(), args.tls_cert.read_bytes())
        channel = grpc.secure_channel(args.api, creds, options=opts)
    elif any((args.tls_ca, args.tls_cert, args.tls_key)):
        p.error("all three TLS files are required")
    else:
        try:
            loopback = ipaddress.ip_address(host.strip("[]")).is_loopback
        except ValueError:
            loopback = False
        if not loopback:
            p.error("plaintext VR worker access is restricted to numeric loopback")
        channel = grpc.insecure_channel(args.api, options=opts)
    device = configure_device(args.device, args.threads)
    try:
        with channel:
            connect(channel, device, args.scratch, args.audit_only)
    except grpc.RpcError as exc:
        logging.error("VR broker disconnected (%s)", exc.code().name)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
