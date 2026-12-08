import argparse
from collections import OrderedDict
from contextlib import closing, contextmanager
import json
from pathlib import Path
from queue import Queue
import random
import re
import signal
import sys
import tempfile
from threading import Event
import time
import traceback

import grpc
import pyarrow.parquet as pq
import torch

from .artifacts import ArtifactCache, digest, upload
from .cancellation import JobCancelled, ensure_active
from .fit_coverage import FitCoverageReplay
from .model_bundle import bundle_weights, load_graph, model_bundle_file, read_manifest
from .network import (
    EXACT_CLOCK_SCHEMA,
    PokerNetwork,
    SCHEMA,
    STRUCTURED,
    STRUCTURED_BLOCKS,
    STRUCTURED_FFN,
    STRUCTURED_WIDTH,
    StructuredAdvantage,
    batch_observations,
)
from .optimizer import OptimizerState, checkpoint_file
from .proto import lab_pb2 as pb
from .proto import lab_pb2_grpc
from .replay_audit import CURVE_STEPS, AdvantageReplayAudit
from .three_max_replay import ThreeMaxReplay
from .transport import worker_channel


class CurrentReplay:
    """Select exactly K of N current rows, preserving order and older rows."""

    def __init__(self, plan, seed):
        if plan.iteration < 1 or plan.current_rows < 0 or plan.max_rows <= 0:
            raise ValueError("invalid current Advantage replay cap")
        self.iteration = plan.iteration
        self.left = plan.current_rows
        self.want = min(plan.current_rows, plan.max_rows)
        self.rng = random.Random(f"pokerlab-advantage-replay-cap-v1:{seed}")

    def keep(self, iteration):
        if not 1 <= iteration <= self.iteration:
            raise ValueError("iteration outside the Advantage replay plan")
        if iteration < self.iteration:
            return True
        if not self.left:
            raise ValueError("more current rows than declared in the Advantage replay plan")
        keep = self.want == self.left or self.want > 0 and self.rng.randrange(self.left) < self.want
        self.left -= 1
        self.want -= keep
        return keep

    def check(self):
        if self.left or self.want:
            raise ValueError("fewer current rows than declared in the Advantage replay plan")


def reservoir(shards, capacity, rng, cancel=None, current_replay=None, exact_blind_clock=None):
    rows = []
    seen = 0
    for shard in shards:
        with pq.ParquetFile(shard) as source:
            for batch in source.iter_batches(
                batch_size=2048, columns=["observation", "target", "iteration"]
            ):
                ensure_active(cancel)
                for obs, target, iteration in zip(*(c.to_pylist() for c in batch.columns)):
                    if (exact_blind_clock is not None
                            and pb.Observation.FromString(obs).exact_blind_clock != exact_blind_clock):
                        raise ValueError("incompatible blind clock schema in replay")
                    if current_replay is not None and not current_replay.keep(iteration):
                        continue
                    seen += 1
                    if len(rows) < capacity:
                        rows.append((obs, target, iteration))
                    else:
                        j = rng.randrange(seen)
                        if j < capacity:
                            rows[j] = (obs, target, iteration)
    ensure_active(cancel)
    if current_replay is not None:
        current_replay.check()
    if not rows:
        raise ValueError("no retained samples in the traversal shards")
    return rows, seen


class OpeningReplay:
    """Oversample the first decision of each hand within the existing reservoir."""

    def __init__(self, rows, quota, cancel=None):
        self.rows = rows
        self.quota = quota
        self.openings = []
        self.other = []
        for i, row in enumerate(rows):
            if i % 2048 == 0:
                ensure_active(cancel)
            obs = pb.Observation.FromString(row[0])
            opening = obs.globals and obs.globals[0] == 0 and not obs.history and obs.legal & 1
            (self.openings if opening else self.other).append(row)

    def sample(self, rng, size):
        if not self.openings or not self.other:
            return rng.sample(self.rows, size)
        n = max(min(self.quota, size, len(self.openings)), size - len(self.other))
        batch = rng.sample(self.openings, n) + rng.sample(self.other, size - n)
        rng.shuffle(batch)
        return batch


def checkpoint_schema(message):
    if message.head not in ("advantage", "policy"):
        raise ValueError(f"unsupported network head: {message.head}")
    if message.profile_id:
        raise ValueError("action heads cannot have a continuation profile")
    if message.stable_advantage_inference and message.head != "advantage":
        raise ValueError("stable Advantage inference requires an Advantage head")
    return EXACT_CLOCK_SCHEMA if message.exact_blind_clock else SCHEMA


def splice_encoder_block(base, donor, block):
    prefix = f"encoder.layers.{block}."
    keys = {k for k in base if k.startswith(prefix)}
    if not keys or keys != {k for k in donor if k.startswith(prefix)}:
        raise ValueError("Policy parents have incompatible encoder blocks")
    if any(donor[k].shape != base[k].shape or donor[k].dtype != base[k].dtype for k in keys):
        raise ValueError("Policy parents have incompatible encoder tensors")
    return {k: donor[k] if k in keys else v for k, v in base.items()}


class Worker:
    def __init__(self, device, resident, cache, audit_advantage_replay=False):
        self.device = device
        self.resident = resident
        self.models = OrderedDict()
        self.audit_advantage_replay = audit_advantage_replay
        self.artifacts = cache

    @contextmanager
    def checkpoint_path(self, model, remote, cancel):
        ensure_active(cancel)
        if remote is not None:
            if remote.sha256 != model.id:
                raise ValueError("signed checkpoint does not match model ID")
            with self.artifacts.fetch(remote, cancel=cancel) as path:
                yield path
        else:
            path = Path(model.path)
            if digest(path, cancel) != model.id:
                raise ValueError(f"checkpoint digest mismatch: {path.name}")
            yield path

    def validate_checkpoint(self, model, checkpoint):
        if (
            checkpoint["schema"] != checkpoint_schema(model)
            or checkpoint["head"] != model.head
            or checkpoint.get("profile_id", "") != model.profile_id
            or checkpoint.get("stable_advantage_inference", False) != model.stable_advantage_inference
            or model.architecture and checkpoint.get("architecture") != model.architecture
        ):
            raise ValueError(f"checkpoint schema or head mismatch: {model.id[:12]}")

    def read_checkpoint(self, model, remote, cancel):
        with self.checkpoint_path(model, remote, cancel) as path:
            checkpoint = read_manifest(path)
            if checkpoint is None:
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            else:
                self.validate_checkpoint(model, checkpoint)
                checkpoint["weights"] = bundle_weights(load_graph(path, "cpu"))
        self.validate_checkpoint(model, checkpoint)
        ensure_active(cancel)
        return checkpoint

    def load(self, model, remote=None, cancel=None):
        ensure_active(cancel)
        key = (model.id, model.head, model.profile_id, model.exact_blind_clock, model.stable_advantage_inference,
               model.architecture)
        if key in self.models:
            self.models.move_to_end(key)
            return self.models[key]
        if len(self.models) == self.resident:
            self.models.popitem(last=False)
        with self.checkpoint_path(model, remote, cancel) as path:
            manifest = read_manifest(path)
            if manifest is not None:
                self.validate_checkpoint(model, manifest)
                net = load_graph(path, self.device)
            else:
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                self.validate_checkpoint(model, checkpoint)
                net = PokerNetwork(checkpoint["width"], checkpoint["blocks"])
                net.load_state_dict(checkpoint["weights"])
                net.to(self.device).eval()
                if model.stable_advantage_inference:
                    net.use_training_encoder_path()
        ensure_active(cancel)
        self.models[key] = net
        return net

    def policy_weights(self, job, remote, cancel):
        init = job.policy_init
        donor = init.HasField("donor")
        if (job.head != "policy" or not init.HasField("base")
                or init.base.head != "policy" or init.base.profile_id
                or init.base.exact_blind_clock != job.exact_blind_clock
                or donor and (init.donor.head != "policy" or init.donor.profile_id
                              or init.donor.exact_blind_clock != job.exact_blind_clock
                              or not 0 <= init.block < job.blocks)
                or not donor and (init.block or init.HasField("donor_link"))):
            raise ValueError("invalid Policy initialization")
        # The optimizer snapshot already contains the initialized weights.
        if job.resume_step:
            return None

        def weights(parent, link_field):
            if remote != init.HasField(link_field):
                raise ValueError("parent checkpoint transport does not match the Policy dataset")
            link = getattr(init, link_field) if remote else None
            ckpt = self.read_checkpoint(parent, link, cancel)
            if (ckpt["width"], ckpt["blocks"]) != (job.width, job.blocks):
                raise ValueError("Policy parent architecture differs from training")
            return ckpt["weights"]

        base = weights(init.base, "base_link")
        return splice_encoder_block(base, weights(init.donor, "donor_link"), init.block) if donor else base

    def lineage_weights(self, job, remote, cancel):
        parent = job.lineage_parent
        has_link = job.HasField("lineage_parent_link")
        if (job.HasField("policy_init") or parent.head != job.head
                or parent.exact_blind_clock != job.exact_blind_clock
                or parent.stable_advantage_inference != job.stable_advantage_inference
                or not re.fullmatch(r"[a-f0-9]{64}", parent.id)
                or parent.profile_id
                or has_link != bool(remote and not job.resume_step)):
            raise ValueError("invalid same-lineage initialization")
        if job.resume_step:
            # This task's optimizer snapshot already includes the weights.
            return None
        ckpt = self.read_checkpoint(parent, job.lineage_parent_link if remote else None, cancel)
        if ((ckpt["width"], ckpt["blocks"]) != (job.width, job.blocks)
                or job.architecture != ckpt.get("architecture", "")
                or job.architecture and ckpt.get("ffn") != job.ffn):
            raise ValueError("lineage parent architecture differs from training")
        return ckpt["weights"]

    @torch.inference_mode()
    def infer(self, data, cancel=None):
        if not data.observations:
            raise ValueError("empty inference batch")
        remote = data.checkpoint if data.HasField("checkpoint") else None
        net = self.load(data.model, remote, cancel)
        ensure_active(cancel)
        logits = net(*batch_observations(data.observations, self.device, data.model.exact_blind_clock))
        result = logits.float().cpu().tolist()
        ensure_active(cancel)
        return pb.Predictions(rows=[pb.Prediction(values=row) for row in result])

    def training_shards(self, job, cancel=None):
        if not job.HasField("dataset_index"):
            for shard in job.shards:
                ensure_active(cancel)
                yield shard
            return
        with self.artifacts.fetch(job.dataset_index, retain=False, cancel=cancel) as index:
            with index.open("rb") as rows:
                while line := rows.readline(8193):
                    if len(line) > 8192:
                        raise ValueError("signed dataset index row exceeds 8 KiB")
                    link = pb.ArtifactLink(**json.loads(line))
                    with self.artifacts.fetch(link, cancel=cancel) as path:
                        yield path

    def train(self, job, send_progress, cancel=None, send_checkpoint=None):
        ensure_active(cancel)
        schema = checkpoint_schema(job)
        if min(job.steps, job.batch_size, job.reservoir_size) <= 0:
            raise ValueError("training budget must be positive")
        structured = job.architecture == STRUCTURED
        if structured:
            if (job.head != "advantage" or not job.stable_advantage_inference or not job.advantage_fit_coverage
                    or (job.width, job.blocks, job.ffn) != (STRUCTURED_WIDTH, STRUCTURED_BLOCKS, STRUCTURED_FFN)
                    or not job.rules_json):
                raise ValueError("invalid structured Advantage fit")
            rules = json.loads(job.rules_json)
        elif job.architecture or job.ffn or job.rules_json:
            raise ValueError("unsupported training architecture")
        policy_lr = job.policy_learning_rate
        if policy_lr != 0 and (job.head != "policy" or not 1e-6 <= policy_lr <= 1e-2):
            raise ValueError("a learning-rate override must be in [1e-6, 1e-2] and used only for Policy")
        opening_quota = job.advantage_opening_quota
        if not 0 <= opening_quota < job.batch_size or opening_quota and job.head != "advantage":
            raise ValueError("opening quotas require an Advantage minibatch with space for other decisions")
        if job.advantage_3max_replay and (
            job.head != "advantage" or not job.exact_blind_clock or job.batch_size < 16
            or job.reservoir_size < job.batch_size or opening_quota or job.HasField("advantage_replay_cap")
        ):
            raise ValueError("3-Max replay requires exact-clock Advantage and no other replay overrides")
        accumulation = job.advantage_microbatches
        if accumulation and (accumulation != 2 or not (job.advantage_3max_replay or job.advantage_fit_coverage) or job.batch_size != 128
                             or job.reservoir_size < accumulation * job.batch_size):
            raise ValueError("Advantage accumulation requires two 128-row replay microbatches")
        if job.advantage_fit_coverage and (job.head != "advantage" or not job.exact_blind_clock or accumulation != 2
                                           or job.advantage_3max_replay or opening_quota or job.HasField("advantage_replay_cap")
                                           or job.reservoir_size < job.steps * accumulation * job.batch_size):
            raise ValueError("fit coverage requires two full Advantage microbatches, an exact clock, and no other replay overrides")
        current_replay = None
        if job.HasField("advantage_replay_cap"):
            if job.head != "advantage":
                raise ValueError("a current replay cap is only supported by Advantage")
            current_replay = CurrentReplay(job.advantage_replay_cap, job.seed)
        snapshots = job.checkpoint_every > 0
        if (job.checkpoint_every < 0 or snapshots != bool(job.checkpoint_upload_url)
                or snapshots != bool(job.plan_id) or snapshots and (
                    send_checkpoint is None or not re.fullmatch(r"[a-f0-9]{64}", job.plan_id))
                or not 0 <= job.resume_step <= job.steps
                or bool(job.resume_step) != job.HasField("resume_checkpoint")
                or job.resume_step and not snapshots):
            raise ValueError("inconsistent optimizer checkpoint configuration")
        remote = bool(job.upload_url)
        if remote != job.HasField("dataset_index") or remote and job.shards:
            raise ValueError("inconsistent training artifact transport")
        if job.HasField("lineage_parent_link") and not job.HasField("lineage_parent"):
            raise ValueError("lineage link without a parent")
        trace = self.audit_advantage_replay and job.head == "advantage"
        if trace and (remote or snapshots or current_replay is not None or job.steps != CURVE_STEPS[-1]
                      or job.HasField("lineage_parent") or job.advantage_3max_replay or job.advantage_fit_coverage):
            raise ValueError("replay audit requires a local scratch Advantage curve")
        if remote:
            temporary_directory = self.artifacts.root
        else:
            path = Path(job.output)
            if path.exists():
                raise FileExistsError(f"immutable checkpoint already exists: {path.name}")
            temporary_directory = path.parent
        self.models.clear()
        rng = random.Random(job.seed)
        torch.manual_seed(job.seed % (2**63 - 1))
        with closing(self.training_shards(job, cancel)) as shards:
            rows, seen = reservoir(shards, job.reservoir_size, rng, cancel, current_replay, job.exact_blind_clock)
        three_max = ThreeMaxReplay(rows, cancel) if job.advantage_3max_replay else None
        coverage = FitCoverageReplay(rows, rng, job.steps, job.batch_size, cancel) if job.advantage_fit_coverage else None
        replay = OpeningReplay(rows, opening_quota, cancel) if opening_quota else three_max
        audit = AdvantageReplayAudit(rows, path) if trace else None
        batch_size = min(job.batch_size, len(rows))
        if accumulation and three_max is not None and len(three_max.index) < accumulation * job.batch_size:
            raise ValueError("not enough unique observations for the effective Advantage batch")
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        net = (StructuredAdvantage(job.width, job.blocks, job.ffn, rules) if structured
               else PokerNetwork(job.width, job.blocks)).to(self.device)
        if job.HasField("policy_init"):
            initial = self.policy_weights(job, remote, cancel)
            if initial is not None:
                net.load_state_dict(initial)
            del initial
        if job.HasField("lineage_parent"):
            initial = self.lineage_weights(job, remote, cancel)
            if initial is not None:
                net.load_state_dict(initial)
            del initial
        optimizer = torch.optim.AdamW(net.parameters(), lr=policy_lr or 3e-4)

        def model_metadata():
            state = {
                "schema": schema,
                "head": job.head,
                "profile_id": job.profile_id,
                "width": job.width,
                "blocks": job.blocks,
            }
            if job.stable_advantage_inference:
                state["stable_advantage_inference"] = True
            return state

        def model_state():
            return {**model_metadata(), "weights": {k: v.cpu() for k, v in net.state_dict().items()}}

        loss_sum = 0.0
        if snapshots:
            state = OptimizerState(job.plan_id, self.device, net, optimizer, rng, len(rows), seen,
                                   three_max, batch_size, accumulation or 1,
                                   coverage.receipt.selection_sha256 if coverage else "")
            if job.resume_step:
                with self.artifacts.fetch(job.resume_checkpoint, retain=False, cancel=cancel) as checkpoint:
                    loss_sum = state.restore(checkpoint, job.resume_step)
                ensure_active(cancel)
                send_progress(pb.Progress(step=job.resume_step, steps=job.steps, loss=loss_sum / job.resume_step))
        def weighted_errors(records):
            obs, targets, iterations = zip(*records)
            target = torch.tensor(targets, device=self.device, dtype=torch.float32)
            weight = torch.tensor(iterations, device=self.device, dtype=torch.float32)
            x = batch_observations(obs, self.device, job.exact_blind_clock)
            legal = x[-1]
            pred = net(*x).float()
            if job.head == "advantage":
                errors = ((pred - target).square() * legal).sum(dim=1) / legal.sum(dim=1)
            else:
                log_p = pred.masked_fill(~legal, -1e9).log_softmax(dim=1)
                errors = -(target * log_p).sum(dim=1)
            return (errors * weight).sum(), weight

        for step in range(job.resume_step + 1, job.steps + 1):
            ensure_active(cancel)
            if accumulation:
                batches = coverage.batches[step-1] if coverage else three_max.microbatch_pair(rng, batch_size)
                total_weight = sum(row[2] for batch in batches for row in batch)
            else:
                records = replay.sample(rng, batch_size) if replay is not None else rng.sample(rows, batch_size)
                batches, total_weight = (records,), None
                if audit is not None:
                    audit.record(records)
            optimizer.zero_grad(set_to_none=True)
            for records in batches:
                ensure_active(cancel)
                numerator, weight = weighted_errors(records)
                loss = numerator / (weight.sum() if total_weight is None else total_weight)
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite training loss")
                loss.backward()
                loss_sum += loss.detach().item()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            if audit is not None and step in CURVE_STEPS[:-1]:
                audit.snapshot(step, model_state(), loss_sum / step, cancel)
            if step == 1 or step == job.steps or step % max(1, job.steps // 20) == 0:
                ensure_active(cancel)
                send_progress(pb.Progress(step=step, steps=job.steps, loss=loss_sum / step))
            if snapshots and (step % job.checkpoint_every == 0 or step == job.steps):
                with checkpoint_file(self.artifacts.root, state.snapshot(step, loss_sum), cancel) as (snap, sha):
                    upload(snap, job.checkpoint_upload_url, cancel)
                    send_checkpoint(pb.TrainingCheckpoint(step=step, sha256=sha))

        ensure_active(cancel)
        if structured:
            examples = [batch_observations([row[0] for row in micro[:16]], self.device, job.exact_blind_clock)
                        for micro in coverage.batches[-1]]
            metadata = {**model_metadata(), "architecture": job.architecture, "ffn": job.ffn, "rules": rules}
            output = model_bundle_file(temporary_directory, net, metadata, examples, cancel)
        else:
            output = checkpoint_file(temporary_directory, model_state(), cancel)
        with output as (temp, sha):
            if remote:
                upload(temp, job.upload_url, cancel)
            else:
                # No overwrite, even if another request races this one.
                ensure_active(cancel)
                path.hardlink_to(temp)
        if audit is not None:
            audit.report(job.steps, path, sha, loss_sum / job.steps)
            audit.finish()
        trained = pb.Trained(
            model=pb.Model(id=sha, head=job.head, path=job.output, profile_id=job.profile_id,
                           exact_blind_clock=job.exact_blind_clock,
                           stable_advantage_inference=job.stable_advantage_inference, architecture=job.architecture),
            examples=len(rows),
            seen=seen,
            loss=loss_sum / job.steps,
            resumed_from_step=job.resume_step,
            advantage_opening_quota=opening_quota,
            advantage_opening_pool=len(replay.openings) if opening_quota else 0,
            policy_initialized=job.HasField("policy_init"),
            policy_learning_rate=policy_lr,
            lineage_parent_id=job.lineage_parent.id,
            advantage_microbatches=accumulation,
        )
        if current_replay is not None:
            trained.advantage_replay_cap.CopyFrom(job.advantage_replay_cap)
        if three_max is not None:
            trained.three_max_replay.CopyFrom(
                three_max.receipt(job.steps * min(batch_size, len(three_max.index)) * (accumulation or 1)))
        if coverage is not None:
            trained.fit_coverage.CopyFrom(coverage.receipt)
        if self.device.type == "cuda":
            trained.cuda_memory.peak_allocated_bytes = torch.cuda.max_memory_allocated(self.device)
            trained.cuda_memory.peak_reserved_bytes = torch.cuda.max_memory_reserved(self.device)
        return trained


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--address", required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--resident", type=int, default=4)
    parser.add_argument("--scratch-dir", help="parent directory for the worker's private artifact cache")
    parser.add_argument("--artifact-cache-mib", type=int, default=4096)
    parser.add_argument("--tls-ca", help="trusted worker CA PEM for gRPC mTLS")
    parser.add_argument("--tls-cert", help="neural worker certificate PEM for gRPC mTLS")
    parser.add_argument("--tls-key", help="neural worker private key PEM for gRPC mTLS")
    parser.add_argument("--reconnect", action="store_true", help="keep this worker alive across broker restarts")
    parser.add_argument("--audit-advantage-replay", action="store_true", help="local curve checkpoints and replay exposure receipts")
    args = parser.parse_args()
    if min(args.threads, args.resident) <= 0 or args.artifact_cache_mib < 0:
        parser.error("invalid worker thread, residency or artifact cache budget")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested; install a CUDA PyTorch wheel and check the driver")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    signal.signal(signal.SIGTERM, shutdown)
    try:
        channel = worker_channel(args.address, args.tls_ca, args.tls_cert, args.tls_key)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    with channel, tempfile.TemporaryDirectory(prefix="pokerlab-artifacts-", dir=args.scratch_dir) as scratch:
        target = torch.device(device)
        worker = Worker(target, args.resident, ArtifactCache(scratch, args.artifact_cache_mib << 20),
                        audit_advantage_replay=args.audit_advantage_replay)
        label = device
        if target.type == "cuda":
            gpu = torch.cuda.get_device_properties(target)
            label = f"{device} ({gpu.name}, {gpu.total_memory >> 20} MiB)"
        error = serve_worker(worker, channel, f"{label} / torch {torch.__version__}", args.reconnect)
        if error:
            sys.exit(error)


def shutdown(_signal, _frame):
    raise SystemExit(0)


def serve_worker(worker, channel, device, reconnect):
    delay = 0.25
    timeout = 5 if reconnect else 30
    retryable = {grpc.StatusCode.OK, grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.CANCELLED,
                 grpc.StatusCode.ALREADY_EXISTS}
    while True:
        ready = grpc.channel_ready_future(channel)
        connected = None
        try:
            ready.result(timeout=timeout)
            connected = time.monotonic()
            code, detail = serve(worker, channel, device)
        except grpc.FutureTimeoutError:
            code = grpc.StatusCode.UNAVAILABLE
            detail = f"broker not ready within {timeout} seconds; check networking and TLS"
        finally:
            ready.cancel()
        message = f"gRPC worker stream closed: {code.name}: {detail}"
        if not reconnect or code not in retryable:
            return "" if code == grpc.StatusCode.OK else message
        if connected is not None and time.monotonic() - connected >= 5:
            delay = 0.25
        print(f"{message}; reconnecting in {delay:g}s", file=sys.stderr, flush=True)
        time.sleep(delay)
        delay = min(delay * 2, 5)


def serve(worker, channel, device):
    queue = Queue()
    cancelled = Event()

    def events():
        yield pb.Event(ready=device, supports_optimizer_checkpoints=True, supports_policy_initialization=True,
                       supports_advantage_opening_quota=True, supports_advantage_replay_cap=True,
                       supports_policy_learning_rate=True, supports_lineage_initialization=True,
                       supports_exact_blind_clock=True, supports_stable_advantage_inference=True,
                       supports_advantage_3max_replay=True, supports_advantage_microbatches=True,
                       supports_advantage_fit_coverage=True, supports_structured_advantage=True)
        while (event := queue.get()) is not None:
            if cancelled.is_set():
                return
            yield event

    def cancel():
        cancelled.set()
        queue.put(None)

    stream = lab_pb2_grpc.NeuralStub(channel).Connect(events())
    if not stream.add_callback(cancel):
        cancel()
    try:
        for request in stream:
            job_id = request.id
            try:
                if request.HasField("inference"):
                    result = pb.Event(id=job_id, predictions=worker.infer(request.inference, cancelled))
                elif request.HasField("training"):
                    def send_checkpoint(checkpoint):
                        ensure_active(cancelled)
                        queue.put(pb.Event(id=job_id, training_checkpoint=checkpoint))
                        ack = next(stream, None)
                        if ack is None:
                            raise JobCancelled()
                        if ack.id != job_id or ack.WhichOneof("job") != "checkpoint_ack" or ack.checkpoint_ack != checkpoint.step:
                            raise ValueError("unexpected optimizer checkpoint acknowledgement")

                    trained = worker.train(
                        request.training,
                        lambda p: queue.put(pb.Event(id=job_id, progress=p)),
                        cancelled,
                        send_checkpoint,
                    )
                    result = pb.Event(id=job_id, trained=trained)
                else:
                    raise ValueError("unknown neural job")
                ensure_active(cancelled)
            except JobCancelled:
                print(f"discarded {request.WhichOneof('job')} job {job_id}: broker stream closed",
                      file=sys.stderr, flush=True)
                break
            except grpc.RpcError:
                # The checkpoint ACK is received from inside the training job.
                if request.HasField("training"):
                    print(f"discarded training job {job_id}: broker stream closed", file=sys.stderr, flush=True)
                raise
            except Exception as exc:
                if cancelled.is_set():
                    break
                traceback.print_exc(file=sys.stderr)
                result = pb.Event(id=job_id, error=str(exc))
            queue.put(result)
        return stream.code(), stream.details()
    except grpc.RpcError as exc:
        return exc.code(), exc.details()
    finally:
        stream.cancel()
        cancel()


if __name__ == "__main__":
    main()
