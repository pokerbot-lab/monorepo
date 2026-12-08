from contextlib import nullcontext
import math
import os
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .artifacts import ArtifactCache, digest
from .cancellation import JobCancelled
from .network import EXACT_CLOCK_SCHEMA, PokerNetwork, batch_observations
from .proto import lab_pb2 as pb
from .test_three_max_replay import observation
from .worker import CurrentReplay, OpeningReplay, Worker, reservoir, splice_encoder_block


class TestWorker(unittest.TestCase):
    def test_stable_advantage_inference_matches_fit_and_preserves_legacy(self):
        g = [0] * 32
        g[7], g[15] = 20, 1500
        rows = [pb.Observation(cards=[1, 13, 0, 0, 0, 0, 0], globals=g, legal=0b100110),
                pb.Observation(cards=[5, 11, 35, 20, 17, 0, 0], globals=g,
                               history=[0, 2, 0, 40, 40, 70], legal=0b11)]
        rows = [row.SerializeToString() for row in rows]
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            with self.subTest(device=device), TemporaryDirectory() as tmp:
                p = Path(tmp)
                shard = p / "rows.parquet"
                pq.write_table(pa.table({"observation": rows, "target": [[0.] * 6] * len(rows),
                                         "iteration": [1] * len(rows)}), shard)
                worker = Worker(torch.device(device), 2, None)
                job = pb.Training(head="advantage", width=64, blocks=1, steps=1, batch_size=2, reservoir_size=2,
                                  shards=[str(shard)], output=str(p / "legacy.pt"))
                legacy = worker.train(job, lambda _: None).model
                job.output = str(p / "stable.pt")
                job.stable_advantage_inference = True
                stable = worker.train(job, lambda _: None).model
                self.assertTrue(stable.stable_advantage_inference)
                ckpt = worker.read_checkpoint(stable, None, None)
                train_net = PokerNetwork(64, 1).to(device)
                train_net.load_state_dict(ckpt["weights"])
                expected = train_net(*batch_observations(rows, device)).detach().cpu()
                # Test routing, not whether the local torch build happens to
                # round a particular weight's regret through zero.
                with patch.object(torch, "_transformer_encoder_layer_fwd",
                                  wraps=torch._transformer_encoder_layer_fwd) as fused:
                    actual = worker.infer(pb.Inference(model=stable, observations=rows))
                    fused.assert_not_called()
                    torch.testing.assert_close(torch.tensor([list(r.values) for r in actual.rows]),
                                               expected, rtol=5e-6, atol=1e-6)
                    worker.infer(pb.Inference(model=legacy, observations=rows))
                    fused.assert_called_once()
                stable.stable_advantage_inference = False
                with self.assertRaisesRegex(ValueError, "checkpoint schema or head mismatch"):
                    worker.infer(pb.Inference(model=stable, observations=rows))

    def test_exact_clock_checkpoint_and_replay_are_not_interchangeable(self):
        worker = Worker(torch.device("cpu"), 2, None)
        row = pb.Observation(cards=[1, 13, 0, 0, 0, 0, 0], globals=[0] * 32, legal=3,
                             exact_blind_clock=True)
        row.globals[4], row.globals[5], row.globals[7] = 6, 16, 20
        exact = row.SerializeToString()
        row.exact_blind_clock = False
        legacy = row.SerializeToString()
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            clean, mixed = path / "clean.parquet", path / "mixed.parquet"
            for dest, rows in [(clean, [exact]), (mixed, [exact, legacy])]:
                pq.write_table(pa.table({"observation": rows, "target": [[.1, -.1, 0, 0, 0, 0]] * len(rows),
                                         "iteration": [1] * len(rows)}), dest)
            job = pb.Training(head="advantage", width=32, blocks=1, steps=1, batch_size=1, reservoir_size=1,
                              shards=[str(mixed)], output=str(path / "trained.pt"), exact_blind_clock=True)
            with self.assertRaisesRegex(ValueError, "incompatible blind clock schema"):
                worker.train(job, lambda _: None)
            job.shards[0] = str(clean)
            fit = worker.train(job, lambda _: None)
            self.assertTrue(fit.model.exact_blind_clock)
            self.assertEqual(worker.read_checkpoint(fit.model, None, None)["schema"], EXACT_CLOCK_SCHEMA)
            self.assertEqual(len(worker.infer(pb.Inference(model=fit.model, observations=[exact])).rows), 1)
            with self.assertRaisesRegex(ValueError, "observation layout"):
                worker.infer(pb.Inference(model=fit.model, observations=[legacy]))
            # This must not hit the cache entry created by the proper model.
            fit.model.exact_blind_clock = False
            with self.assertRaisesRegex(ValueError, "checkpoint schema or head mismatch"):
                worker.infer(pb.Inference(model=fit.model, observations=[legacy]))

    def test_current_replay_is_exact_ordered_and_reproducible(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            shards = [directory / f"{i}.parquet" for i in range(3)]
            old = [b"old A", b"old B", b"old C"]
            newest = [f"new {i}".encode() for i in range(24)]
            for path, rows, it in zip(shards, [old, newest[:8], newest[8:]], [1, 3, 3], strict=True):
                pq.write_table(pa.table({"observation": rows, "target": [[0.]] * len(rows),
                                         "iteration": [it] * len(rows)}), path, row_group_size=5)
            plan = pb.AdvantageReplayCap(iteration=3, current_rows=24, max_rows=7)
            sample = lambda seed: reservoir(shards, 40, random.Random(99), current_replay=CurrentReplay(plan, seed))
            rows, seen = sample(101)
            self.assertEqual(sample(101), (rows, seen))
            self.assertNotEqual(sample(102), (rows, seen))
            self.assertEqual(seen, 10)
            self.assertEqual([row[0] for row in rows[:3]], old)
            result = [row[0] for row in rows[3:]]
            self.assertEqual(len(set(result)), 7)
            self.assertEqual(result, [x for x in newest if x in result])

            # If nothing is dropped, not even the original reservoir RNG can change.
            plan.max_rows = 24
            a, b = random.Random(22), random.Random(22)
            self.assertEqual(reservoir(shards, 5, a), reservoir(shards, 5, b, current_replay=CurrentReplay(plan, 101)))
            self.assertEqual(a.getstate(), b.getstate())
            for count, error in [(23, "more"), (25, "fewer")]:
                plan.current_rows = count
                with self.assertRaisesRegex(ValueError, f"{error} current rows"):
                    sample(101)

    def test_current_replay_cap_is_advantage_only(self):
        worker = Worker(torch.device("cpu"), 2, None)
        job = pb.Training(head="policy", steps=1, batch_size=2, reservoir_size=4,
                          advantage_replay_cap=pb.AdvantageReplayCap(iteration=3, current_rows=4, max_rows=2))
        with self.assertRaisesRegex(ValueError, "only supported by Advantage"):
            worker.train(job, lambda _: None)

    def test_opening_quota_samples_without_replacement_and_fills_short_strata(self):
        def row(i, street=0, history=(), legal=0b111):
            return (pb.Observation(cards=[i + 1, 25, 0, 0, 0, 0, 0], globals=[street] + [0] * 31,
                                   history=history, legal=legal).SerializeToString(), i)

        first = [row(i) for i in range(3)]
        others = [row(3, street=1), row(4, history=[0] * 6), row(5, legal=0b110)]
        replay = OpeningReplay([*first, *others], 2)
        self.assertEqual(replay.openings, first)
        self.assertEqual(replay.other, others)
        rng = random.Random(100)
        state = rng.getstate()
        batch = replay.sample(rng, 4)
        self.assertEqual(len(set(batch)), 4)
        self.assertEqual(sum(r in first for r in batch), 2)
        rng.setstate(state)
        self.assertEqual(replay.sample(rng, 4), batch)

        scarce = OpeningReplay([first[0], *others], 2)
        self.assertEqual(sum(r in first for r in scarce.sample(rng, 3)), 1)
        self.assertEqual(set(OpeningReplay([*first, others[0]], 1).sample(rng, 4)), set([*first, others[0]]))
        self.assertEqual(OpeningReplay(others, 2).sample(random.Random(1), 2), random.Random(1).sample(others, 2))

    def test_opening_quota_is_advantage_only(self):
        worker = Worker(torch.device("cpu"), 2, None)
        job = pb.Training(head="policy", steps=1, batch_size=2, reservoir_size=4, advantage_opening_quota=1)
        with self.assertRaisesRegex(ValueError, "require an Advantage minibatch"):
            worker.train(job, lambda _: None)

    def test_rejects_invalid_policy_learning_rate(self):
        worker = Worker(torch.device("cpu"), 2, None)
        for head, rate in (("advantage", 1e-4), ("policy", 0.2), ("policy", math.nan)):
            with self.subTest(head=head, rate=rate):
                job = pb.Training(head=head, steps=1, batch_size=2, reservoir_size=4, policy_learning_rate=rate)
                with self.assertRaisesRegex(ValueError, "learning-rate override"):
                    worker.train(job, lambda _: None)

    def test_policy_crossover_replaces_only_the_selected_block(self):
        torch.manual_seed(11)
        base = PokerNetwork(32, 2).state_dict()
        torch.manual_seed(24)
        donor = PokerNetwork(32, 2).state_dict()
        untouched = base["encoder.layers.1.linear1.weight"].clone()
        child = splice_encoder_block(base, donor, 1)
        self.assertEqual(child.keys(), base.keys())
        for key, tensor in child.items():
            expected = donor if key.startswith("encoder.layers.1.") else base
            self.assertIs(tensor, expected[key])
        self.assertTrue(torch.equal(base["encoder.layers.1.linear1.weight"], untouched))
        self.assertFalse(torch.equal(child["encoder.layers.1.linear1.weight"], untouched))
        with self.assertRaisesRegex(ValueError, "incompatible encoder blocks"):
            splice_encoder_block(base, donor, 2)

    def exercise_heads(self, device):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            cache = ArtifactCache(directory, 0)
            worker = Worker(torch.device(device), 2, cache)
            reference = Worker(torch.device("cpu"), 2, cache)
            for head in ("advantage", "policy"):
                with self.subTest(device=device, head=head):
                    g = [0] * 32
                    g[7], g[15] = 20, 1500
                    observations = [
                        pb.Observation(cards=[1, 22, 0, 0, 0, 0, 0], globals=g, legal=0b111),
                        pb.Observation(cards=[5, 11, 35, 20, 17, 0, 0], globals=g, legal=0b111,
                                       history=[0, 2, 0, 40, 40, 70]),
                    ]
                    targets = [[1., 0., 0., 0., 0., 0.], [0., 1., 0., 0., 0., 0.]]
                    if head == "advantage":
                        observations.extend([
                            pb.Observation(cards=[2, 13, 0, 0, 0, 0, 0], globals=g, legal=0b111),
                            pb.Observation(cards=[3, 18, 44, 30, 12, 0, 0], globals=g, legal=0b111,
                                           history=[1, 1, 0, 20, 20, 40]),
                        ])
                        targets.extend([[0., 0., 1., 0., 0., 0.], [0., -1., 0., 0., 0., 0.]])
                    rows = [x.SerializeToString() for x in observations]
                    dataset = directory / f"{head}.parquet"
                    path = directory / f"{head}.pt"
                    pq.write_table(pa.table({"observation": rows, "target": targets, "iteration": [1] * len(rows)}),
                                   dataset)
                    progress = []
                    job = pb.Training(
                        head=head, shards=[str(dataset)], output=str(path),
                        seed=42, width=32, blocks=1, steps=2, batch_size=2, reservoir_size=4,
                    )
                    if device == "cpu" and head == "advantage":
                        cancel = Event()
                        with self.assertRaises(JobCancelled):
                            worker.train(job, lambda _: cancel.set(), cancel)
                        self.assertFalse(path.exists())
                        self.assertFalse(list(directory.glob(".weights-*")))
                    trained = worker.train(job, progress.append)
                    self.assertEqual(trained.model.id, digest(path))
                    self.assertEqual(trained.examples, len(rows))
                    self.assertEqual([p.step for p in progress], [1, 2])
                    self.assertTrue(math.isfinite(trained.loss))
                    self.assertEqual(trained.HasField("cuda_memory"), device == "cuda")
                    if device == "cuda":
                        memory = trained.cuda_memory
                        self.assertGreater(memory.peak_allocated_bytes, 0)
                        self.assertGreaterEqual(memory.peak_reserved_bytes, memory.peak_allocated_bytes)
                    request = pb.Inference(model=trained.model, observations=rows)
                    actual = torch.tensor([list(x.values) for x in worker.infer(request).rows])
                    expected = torch.tensor([list(x.values) for x in reference.infer(request).rows])
                    self.assertEqual(actual.shape, (len(rows), 6))
                    self.assertTrue(torch.isfinite(actual).all())
                    # The checkpoint is portable; logits need not be identical across backends.
                    torch.testing.assert_close(actual, expected, rtol=5e-4, atol=5e-5)
                    single = worker.infer(pb.Inference(model=trained.model, observations=rows[:1]))
                    torch.testing.assert_close(torch.tensor(list(single.rows[0].values)), actual[0],
                                               rtol=5e-4, atol=5e-5)
                    if head == "advantage":
                        self.exercise_optimizer_resume(worker, directory, job)
                        self.exercise_optimizer_resume(worker, directory, job, quota=1)
                        self.exercise_optimizer_resume(worker, directory, job, cap=3)
                    if head == "policy":
                        job.policy_learning_rate = 1e-4
                        self.exercise_optimizer_resume(worker, directory, job)

    def exercise_optimizer_resume(self, worker, directory, source, quota=0, cap=0, balanced_rows=0):
        job = pb.Training()
        job.CopyFrom(source)
        job.steps = 5
        job.batch_size = 128 if job.advantage_microbatches else 32 if balanced_rows else 2 if quota else 1
        job.advantage_opening_quota = quota
        if cap:
            job.advantage_replay_cap.CopyFrom(pb.AdvantageReplayCap(iteration=1, current_rows=4, max_rows=cap))
        job.checkpoint_every = 2
        job.checkpoint_upload_url = "http://example.test/stage"
        job.plan_id = "ab" * 32
        job.output = str(directory / f"{job.head}-full-{quota}-{cap}.pt")
        staged = directory / "staged.pt"
        committed = {}

        def upload(path, *_args):
            shutil.copyfile(path, staged)

        def commit(checkpoint):
            self.assertEqual(digest(staged), checkpoint.sha256)
            saved = directory / f"step-{checkpoint.step}.pt"
            shutil.copyfile(staged, saved)
            committed[checkpoint.step] = saved

        with patch("neural_agent.worker.upload", side_effect=upload):
            full = worker.train(job, lambda _: None, send_checkpoint=commit)
        self.assertEqual(full.advantage_opening_quota, quota)
        self.assertEqual(full.advantage_opening_pool, 2 if quota else 0)
        self.assertEqual(full.HasField("advantage_replay_cap"), bool(cap))
        self.assertEqual(full.seen, balanced_rows or cap or (4 if job.head == "advantage" else 2))
        if job.advantage_fit_coverage:
            sampled = job.batch_size * job.steps * job.advantage_microbatches
            self.assertEqual(full.fit_coverage.sampled_rows, sampled)
            self.assertFalse(full.HasField("three_max_replay"))
            snap = torch.load(committed[2], map_location="cpu", weights_only=True)
            self.assertEqual(snap["selection_sha256"], full.fit_coverage.selection_sha256)
        elif balanced_rows:
            self.assertGreater(sum(full.three_max_replay.bonus), 0)
            sampled = job.batch_size * job.steps * (job.advantage_microbatches or 1)
            self.assertEqual(full.three_max_replay.sampled_rows, sampled)
            self.assertEqual(full.advantage_microbatches, job.advantage_microbatches)
            if job.advantage_microbatches:
                self.assertEqual(sum(full.three_max_replay.sampled_by_format_street), sampled)
                snap = torch.load(committed[job.steps], map_location="cpu", weights_only=True)
                self.assertTrue(all(v["step"].item() == job.steps for v in snap["adamw"]["state"].values()))
        self.assertEqual(full.policy_learning_rate, source.policy_learning_rate)
        self.assertEqual(list(committed), [2, 4, 5])
        for step in (2, 5):
            saved = committed[step]
            job.resume_step = step
            job.resume_checkpoint.CopyFrom(pb.ArtifactLink(sha256=digest(saved), size=saved.stat().st_size))
            job.output = str(directory / f"{job.head}-resumed-{step}-{quota}-{cap}.pt")
            progress, acks = [], []
            with patch.object(worker.artifacts, "fetch", return_value=nullcontext(saved)):
                with patch("neural_agent.worker.upload", side_effect=upload):
                    resumed = worker.train(job, progress.append, send_checkpoint=acks.append)
            self.assertEqual(resumed.resumed_from_step, step)
            self.assertEqual([p.step for p in progress], list(range(step, 6)))
            self.assertEqual([cp.step for cp in acks], [n for n in (4, 5) if n > step])
            self.assertEqual(resumed.loss, full.loss)
            self.assertEqual(resumed.advantage_opening_quota, full.advantage_opening_quota)
            self.assertEqual(resumed.advantage_opening_pool, full.advantage_opening_pool)
            self.assertEqual(resumed.advantage_replay_cap, full.advantage_replay_cap)
            self.assertEqual(resumed.three_max_replay, full.three_max_replay)
            self.assertEqual(resumed.fit_coverage, full.fit_coverage)
            self.assertEqual(resumed.policy_learning_rate, full.policy_learning_rate)
            expected = torch.load(full.model.path, map_location="cpu", weights_only=True)["weights"]
            actual = torch.load(resumed.model.path, map_location="cpu", weights_only=True)["weights"]
            self.assertEqual(actual.keys(), expected.keys())
            for name, tensor in actual.items():
                a = tensor.contiguous().reshape(-1).view(torch.uint8)
                b = expected[name].contiguous().reshape(-1).view(torch.uint8)
                self.assertTrue(torch.equal(a, b), f"weights differ for {name}")

    def test_heads_on_cpu(self):
        torch.set_num_threads(1)
        self.exercise_heads("cpu")

    def test_three_max_optimizer_resume_is_bitwise_exact(self):
        torch.set_num_threads(1)
        for microbatches, size in [(0, 64), (2, 400)]:
            with self.subTest(microbatches=microbatches), TemporaryDirectory() as tmp:
                directory = Path(tmp)
                shard = directory / "balanced.parquet"
                rows = [observation(i, 14 if i % 5 == 0 else 2, 0, 3).SerializeToString() for i in range(size)]
                rows += rows[:16]
                pq.write_table(pa.table({"observation": rows, "target": [[0.] * 6] * len(rows),
                                         "iteration": [1] * size + [2] * 16}), shard)
                worker = Worker(torch.device("cpu"), 2, ArtifactCache(directory, 0))
                job = pb.Training(head="advantage", width=32, blocks=1, reservoir_size=size + 8, exact_blind_clock=True,
                                  shards=[str(shard)], advantage_3max_replay=True, advantage_microbatches=microbatches)
                self.exercise_optimizer_resume(worker, directory, job, balanced_rows=len(rows))

    def test_fit_coverage_optimizer_resume_is_bitwise_exact(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            shard = directory / "fit-coverage.parquet"
            rows = [observation(i, 2, 0, 3).SerializeToString() for i in range(1400)]
            pq.write_table(pa.table({"observation": rows, "target": [[0.] * 6] * len(rows),
                                     "iteration": [1 + i % 2 for i in range(len(rows))]}), shard)
            worker = Worker(torch.device("cpu"), 2, ArtifactCache(directory, 0))
            job = pb.Training(head="advantage", width=32, blocks=1, reservoir_size=len(rows), exact_blind_clock=True,
                              shards=[str(shard)], advantage_fit_coverage=True, advantage_microbatches=2)
            self.exercise_optimizer_resume(worker, directory, job, balanced_rows=len(rows))

    @unittest.skipUnless(os.getenv("POKERLAB_TEST_CUDA") == "1", "requires an explicit GPU test")
    def test_heads_on_cuda(self):
        self.assertTrue(torch.cuda.is_available(), "install a CUDA PyTorch wheel and check the driver")
        torch.set_num_threads(1)
        self.exercise_heads("cuda")
