import io
from dataclasses import replace
import random
from tempfile import TemporaryDirectory
from threading import Event
import unittest

import torch

from ..proto.lab_pb2 import Observation
from ..cancellation import JobCancelled
from . import vr_pb2 as pb
from .buffers import Buffers, Ring, StrategyBatches, load_buffers, save_buffers
from .dataset import Strategy, Transition
from .fit import Fit, Head, Spec, load_head, load_r_adam, save_head
from .losses import (advantage_loss, average_policy_loss, critic_loss, critic_target,
                     cumulative_target, predictive_policy)
from .networks import ReleasePolicy, build_head
from .observations import collate
from .replay import plan_advantage, plan_advantage_rows
from .worker import Worker


def sample_observation(history=()):
    return Observation(
        exact_blind_clock=True, cards=[2, 14, 0, 0, 0, 0, 0], legal=0b100111,
        globals=[0, 3, 1, 0, 120, len(history), 10, 20, 50, 20, 20, 20, 0, 1, 2, 1500,
                 500, 0, 0, 3, 470, 30, 30, 3, 480, 20, 20, 3, 40, 0, 0, 500],
        history=history,
    )


class TestVR(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_only_audit_worker_exposes_signed_head_scores(self):
        data = [sample_observation().SerializeToString()]

        def fixed_scores(values):
            return lambda *batch: torch.tensor(values).expand_as(batch[-1]).masked_fill(~batch[-1], 0.)

        with TemporaryDirectory() as d:
            worker = Worker(torch.device("cpu"), d, Event(), audit_only=True)
            worker.iteration = 2
            worker.audit_heads = {"R": fixed_scores([-2., 4., -1., 8., 9., 0.]),
                                  "r": fixed_scores([-1., -3., 1., 1., 1., -2.])}
            for role, expected in (
                ("cumulative-raw", [-2., 4., -1., 0., 0., 0.]),
                ("instant-raw", [-1., -3., 1., 0., 0., -2.]),
                ("r-plus-r", [-1., -1., 1., 0., 0., -2.]),
            ):
                pred = worker.infer(pb.Infer(role=role, observations=data, alpha=2.3))
                self.assertEqual(list(pred.rows[0].slots), expected)
            trainer = Worker(torch.device("cpu"), d, Event())
            trainer.iteration = 2
            with self.assertRaisesRegex(ValueError, "invalid VR inference request"):
                trainer.infer(pb.Infer(role="cumulative-raw", observations=data))

    def test_production_heads_and_portable_policy(self):
        dims = {
            "R": (192, 5, 1024, 2000000, 5000000),
            "r": (128, 4, 768, 1000000, 2000000),
            "Q": (192, 5, 1024, 2000000, 5000000),
            "Pi": (192, 4, 768, 1000000, 3000000),
        }
        raw = [sample_observation().SerializeToString(),
               sample_observation([1, 1, 0, 20, 10, 40]).SerializeToString()]
        decision = collate(raw, "cpu")
        critic = collate(raw, "cpu", relative_actors=[2, 1])
        torch.manual_seed(2310)
        for role, settings in dims.items():
            model, parameters = build_head(role, *settings)
            self.assertEqual(parameters, sum(p.numel() for p in model.parameters()))
            x = critic if role == "Q" else decision
            y = model(*x)
            torch.testing.assert_close(y, torch.zeros_like(y), atol=0, rtol=0)
            # At least one real backward step changes nonzero legal output,
            # while inactive actions stay zero.
            loss = (critic_loss(y, torch.tensor([1, 2]), torch.tensor([.1, -.2]))
                    if role == "Q" else advantage_loss(y, torch.ones_like(y), decision[-1]))
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            loss.backward()
            opt.step()
            pred = model(*x)
            self.assertGreater(torch.count_nonzero(pred).item(), 0)
            self.assertEqual(torch.count_nonzero(pred[~decision[-1]]).item(), 0)
            if role == "Pi":
                # Export and load the deployed graph with no critic input.
                release = ReleasePolicy(model).eval()
                binary = io.BytesIO()
                torch.jit.save(torch.jit.script(release), binary)
                binary.seek(0)
                frozen = torch.jit.load(binary)
                with torch.inference_mode():
                    expected = release(*decision)
                    torch.testing.assert_close(frozen(*decision), expected)
                    torch.testing.assert_close(expected.sum(-1), torch.ones(2))
                    self.assertEqual(torch.count_nonzero(expected[~decision[-1]]).item(), 0)
                    single = collate(raw[:1], "cpu")
                    torch.testing.assert_close(frozen(*single)[0], expected[0], atol=1e-6, rtol=1e-5)

    def test_mask_and_bootstrap_targets(self):
        previous = torch.tensor([[3., -8., 10., 4.]], requires_grad=True)
        instant = torch.tensor([[-4., -2., 0., 100.]], requires_grad=True)
        mask = torch.tensor([[True, True, True, False]])
        y = cumulative_target(previous, instant, mask, 2, 2.3)
        torch.testing.assert_close(y, torch.tensor([[-2.5, -2., 5., 0.]]))
        self.assertFalse(y.requires_grad)
        torch.testing.assert_close(predictive_policy(previous, instant, mask, 1, 2.3),
                                   torch.tensor([[0., 0., 1., 0.]]))
        for neg, wanted in [([-5., -1., -3., 100.], [0., 1., 0., 0.]),
                            ([-1., -1., -3., 100.], [.5, .5, 0., 0.])]:
            p = predictive_policy(previous, torch.tensor([neg]), mask, 1, 2.3)
            torch.testing.assert_close(p, torch.tensor([wanted]))
        cont = critic_target(
            torch.tensor([0., .3]), torch.tensor([False, True]),
            torch.tensor([[.4, -.1], [float("nan"), float("nan")]], requires_grad=True),
            torch.tensor([[.5, .5], [float("nan"), float("nan")]]),
            torch.tensor([[True, True], [False, False]]),
        )
        torch.testing.assert_close(cont, torch.tensor([.15, .3]))
        self.assertFalse(cont.requires_grad)

    def test_strategy_age_weight_and_wire_view_validation(self):
        logits = torch.zeros((2, 3), requires_grad=True)
        y = average_policy_loss(
            logits, torch.tensor([[1., 0., 0.], [0., 1., 0.]]),
            torch.tensor([[True, True, False]] * 2), torch.tensor([1, 2]), 2, 2,
        )
        torch.testing.assert_close(y, torch.tensor(.3125))
        y.backward()
        self.assertTrue((logits.grad[:, 2] == 0).all())
        raw = sample_observation()
        with self.assertRaises(ValueError):
            collate([raw.SerializeToString()], "cpu", relative_actors=[3])
        raw.exact_blind_clock = False
        with self.assertRaises(ValueError):
            collate([raw.SerializeToString()], "cpu")

    def test_advantage_fit_never_repeats_a_serialized_input(self):
        obs = [sample_observation([i % 3, 1, 0, i, 0, 40]).SerializeToString() for i in range(13)]
        rows = [(o, [0., 1., 0., 0., 0., -.2]) for o in obs]
        rows.append((obs[0], [0., -3., 0., 0., 0., .2]))
        a = plan_advantage(rows, 5, 2048, 41)
        b = plan_advantage(reversed(rows), 5, 2048, 41)
        self.assertEqual(a, b)
        self.assertEqual((a.steps, a.batch_size, a.seen, a.unique, len(a.rows)), (5, 2, 14, 13, 10))
        self.assertEqual(len({r.observation for r in a.rows}), 10)
        all_rows = plan_advantage(rows, 13, 1, 14)
        merged = next(r for r in all_rows.rows if r.observation == obs[0])
        self.assertEqual((merged.count, merged.target[1], merged.target[5]), (2, -1.0, 0.0))
        with self.assertRaises(ValueError):
            plan_advantage(rows, 14, 2048, 41)

    def test_strategy_batch_is_unique_and_keeps_empirical_mass(self):
        source = [Strategy(b"a", (.5, .5), k) for k in range(1, 4)]
        source.extend((Strategy(b"b", (1., 0.), 1), Strategy(b"c", (0., 1.), 1)))
        sampler, rng = StrategyBatches(source), random.Random(13)
        observed_a = set()
        for _ in range(50):
            batch, weights = sampler.batch(rng, 64)
            self.assertEqual(len(batch), 3)
            self.assertEqual(len({r.observation for r in batch}), 3)
            for row, w in zip(batch, weights):
                if row.observation == b"a":
                    observed_a.add(row.iteration)
                    self.assertAlmostEqual(w, 9. / 5.)
                else:
                    self.assertAlmostEqual(w, 3. / 5.)
        self.assertEqual(observed_a, {1, 2, 3})

    def test_paper_sampler_draws_rows_not_unique_observations(self):
        o = sample_observation().SerializeToString()
        rows = [(o, (0., float(i), 0., 0., 0., 0.)) for i in range(2200)]
        a = plan_advantage_rows(rows, 3, 2048, 41)
        b = plan_advantage_rows(iter(rows), 3, 2048, 41)
        self.assertEqual(a.sha256, b.sha256)
        seen = set()
        for step in range(3):
            batch = a.batch(step)
            ids = {x.target[1] for x in batch}
            self.assertEqual(len(batch), 2048)
            self.assertEqual(len(ids), 2048)
            self.assertEqual({x.observation for x in batch}, {o})
            if seen:
                self.assertTrue(ids & seen)
            seen |= ids
        self.assertNotEqual(a.sha256, plan_advantage_rows(reversed(rows), 3, 2048, 41).sha256)
        with self.assertRaises(ValueError):
            plan_advantage_rows(rows[:2047], 3, 2048, 41)

    def test_long_instant_fit_proves_shared_prefix_and_resumes(self):
        device = torch.device("cpu")
        architecture = Head(32, 1, 64, 1, 100000)
        obs = sample_observation().SerializeToString()
        rows = [(obs, (0., i * .01, -.2, 0., 0., .05)) for i in range(19)]
        r_spec = Spec("r", 1, "b" * 64, architecture, 17, 8, 7, .001,
                      microbatch=3, reference_fit=True, advantage_prefix_steps=4)
        R = Fit(replace(r_spec, role="R", steps=4, advantage_prefix_steps=0), device, rows, {})
        instant = Fit(r_spec, device, rows, {})
        self.assertEqual(instant.prefix_selection, R.selection)
        self.assertNotEqual(instant.selection, R.selection)
        self.assertEqual(instant.adv.order[:4 * 7], R.adv.order)
        for _ in range(5):  # Interrupt after the shared portion.
            instant.advance()
        file = io.BytesIO()
        instant.checkpoint(file)
        file.seek(0)
        resumed = Fit(r_spec, device, rows, {})
        resumed.restore(file, 5)
        for _ in range(3):
            self.assertEqual(instant.advance(), resumed.advance())
        for a, b in zip(instant.model.parameters(), resumed.model.parameters()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_gradient_accumulation_and_exact_resume_all_roles(self):
        device = torch.device("cpu")
        architecture = Head(32, 1, 64, 1, 100000)
        obs = [sample_observation([i % 3, 1, 0, i, 0, 40] * (1 + i % 3)).SerializeToString()
               for i in range(11)]
        advantages = [(o, (0., .1 + i * .01, -.2, 0., 0., .05)) for i, o in enumerate(obs)]
        labels = (0., .6, .3, 0., 0., .1)
        buffers = Buffers.empty(40, 40)
        for i, o in enumerate(obs):
            nx = b"" if i % 3 == 0 else obs[(i + 1) % len(obs)]
            buffers.q.rows.append(Transition(o, i % 3, 1, .2 if not nx else 0., nx, nx, int(bool(nx))))
            buffers.pi.rows.extend((Strategy(o, labels, 1), Strategy(o, labels, 2)))
        buffers.q.seen, buffers.pi.seen = len(buffers.q.rows), len(buffers.pi.rows)
        torch.manual_seed(861)
        parents = {}
        for role in ("R", "r", "Q", "Pi"):
            net, _ = architecture.build(role, device)
            with torch.no_grad():
                net.head[-1].weight.normal_(std=.02)
            parents[role] = net.eval().requires_grad_(False)

        for role in ("R", "r", "Q", "Pi"):
            with self.subTest(role=role):
                # The last microbatch is smaller; gradients must still weight
                # each example exactly as in a single large batch.
                spec = Spec(role, 2, "c" * 64, architecture, 17, 3, 7, .001, microbatch=3)
                inputs = advantages if role in ("R", "r") else buffers
                chunked = Fit(spec, device, inputs, parents)
                whole = Fit(replace(spec, microbatch=spec.batch), device, inputs, parents)
                self.assertAlmostEqual(chunked.advance(), whole.advance(), places=6)
                for a, b in zip(chunked.model.parameters(), whole.model.parameters()):
                    torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=2e-5)
                for group in chunked.optimizer.state.values():
                    self.assertEqual(group["step"].item(), 1)

                saved = io.BytesIO()
                chunked.checkpoint(saved)
                resumed = Fit(spec, device, inputs, parents)
                saved.seek(0)
                resumed.restore(saved, 1)
                for _ in range(2):
                    self.assertEqual(chunked.advance(), resumed.advance())
                for a, b in zip(chunked.model.parameters(), resumed.model.parameters()):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)

                # A partially accrued batch is not an optimizer step.
                interrupted = Fit(spec, device, inputs, parents)
                cancel = Event()
                name = {"R": "_advantage", "r": "_advantage", "Q": "_critic", "Pi": "_strategy"}[role]
                orig = getattr(interrupted, name)
                def stop_after_slice(*args):
                    result = orig(*args)
                    cancel.set()
                    return result
                setattr(interrupted, name, stop_after_slice)
                with self.assertRaises(JobCancelled):
                    interrupted.advance(cancel)
                self.assertEqual(interrupted.step, 0)
                self.assertFalse(interrupted.optimizer.state)

    def test_manual_pi_starts_without_parent_after_first_iteration(self):
        labels = (0., .6, .3, 0., 0., .1)
        buffers = Buffers.empty(40, 40)
        for i in range(8):
            obs = sample_observation([i % 3, 1, 0, i, 0, 40]).SerializeToString()
            buffers.pi.rows.append(Strategy(obs, labels, 4))
        buffers.pi.seen = 8
        spec = Spec("Pi", 4, "c" * 64, Head(32, 1, 64, 1, 100000), 17, 2, 8, .001,
                    microbatch=4, cold_start=True)
        fit = Fit(spec, torch.device("cpu"), buffers, {})
        self.assertNotEqual(fit.advance(), 0.)
        state = io.BytesIO()
        fit.checkpoint(state)
        state.seek(0)
        restored = Fit(spec, torch.device("cpu"), buffers, {})
        restored.restore(state, 1)
        self.assertEqual(fit.advance(), restored.advance())
        with self.assertRaises(ValueError):
            Fit(replace(spec, cold_start=False), torch.device("cpu"), buffers, {})

    def test_fifo_replay_round_trip_and_wrap(self):
        source = Buffers.empty(3, 5)
        rows = [Transition(bytes([i]), 0, 1, .1, b"", b"", 0) for i in range(1, 7)]
        source.update(1, 17, (((r.q, (0.,) * 6), r) for r in rows[:3]))
        source.set_q_mode(True)
        source.update(2, 17, (((r.q, (0.,) * 6), r) for r in rows[3:5]))
        binary = io.BytesIO()
        save_buffers(binary, source)
        recovered = load_buffers(binary, 2, (3, 5))
        self.assertIsInstance(recovered.q, Ring)
        self.assertEqual(recovered.q.seen, 5)
        self.assertEqual(recovered.q.rows, [rows[3], rows[4], rows[2]])
        recovered.update(3, 17, [((b"obs", (0.,) * 6), rows[-1])])
        self.assertEqual(recovered.q.rows, rows[3:])
        legacy = Buffers.empty(2, 5)
        legacy.update(1, 17, (((r.q, (0.,) * 6), r) for r in rows))
        with self.assertRaises(ValueError):
            legacy.set_q_mode(True)

    def test_reference_q_uses_next_policy_and_restores_target_copy(self):
        class Scores(torch.nn.Module):
            def __init__(self, vector, critic=False):
                super().__init__()
                self.register_buffer("vector", torch.tensor(vector))
                self.critic = critic

            def forward(self, *inputs):
                if self.critic:
                    self.assert_expected_actor = inputs[-1].tolist()
                return self.vector.expand(len(inputs[0]), -1)

        device = torch.device("cpu")
        architecture = Head(32, 1, 64, 1, 100000)
        o = sample_observation().SerializeToString()
        alt = sample_observation([1, 1, 0, 20, 10, 40]).SerializeToString()
        terminal = Transition(o, 0, 1, -.25, b"", b"", 0)
        continuation = Transition(o, 0, 1, 0., alt, alt, 2)
        replay = Buffers.empty(4, 4, fifo_q=True)
        replay.q.rows, replay.q.seen = [terminal, continuation], 2
        fresh = {"R": Scores([0., 2., 0., 0., 0., 0.]).eval(),
                 "r": Scores([0., 0., .5, 0., 0., 0.]).eval()}
        spec = Spec("Q", 1, "d" * 64, architecture, 17, 51, 2, .001,
                    microbatch=1, reference_fit=True)
        checker = Fit(spec, device, replay, fresh)
        checker.target_q = Scores([0., .3, .9, 0., 0., 0.], critic=True).eval()
        # σ² weights legal actions 1 and 2 as (2/3,1/3). σ¹ would put
        # all mass on action 2 and incorrectly give .9 instead of .5.
        torch.testing.assert_close(checker._critic_targets([terminal, continuation]), torch.tensor([-.25, .5]))
        self.assertEqual(checker.target_q.assert_expected_actor, [2])

        fit = Fit(spec, device, replay, fresh)
        initial = [p.clone() for p in fit.target_q.parameters()]
        for _ in range(49):
            fit.advance()
        for actual, old in zip(fit.target_q.parameters(), initial):
            torch.testing.assert_close(actual, old, rtol=0, atol=0)
        saved = io.BytesIO()
        fit.checkpoint(saved)
        resumed = Fit(spec, device, replay, fresh)
        saved.seek(0)
        resumed.restore(saved, 49)
        for actual, old in zip(resumed.target_q.parameters(), initial):
            torch.testing.assert_close(actual, old, rtol=0, atol=0)
        self.assertEqual(fit.advance(), resumed.advance())
        for actual, student in zip(fit.target_q.parameters(), fit.model.parameters()):
            torch.testing.assert_close(actual, student, rtol=0, atol=0)
        self.assertEqual(fit.advance(), resumed.advance())
        for actual, restored in zip(fit.model.parameters(), resumed.model.parameters()):
            torch.testing.assert_close(actual, restored, rtol=0, atol=0)

    def test_reference_r_carries_adam_moments(self):
        device = torch.device("cpu")
        shape = Head(32, 1, 64, 1, 100000)
        o = sample_observation().SerializeToString()
        rows = [(o, (0., .2, -.3, 0., 0., .1))]
        spec = Spec("R", 1, "e" * 64, shape, 17, 1, 1, .001, microbatch=1, reference_fit=True)
        first = Fit(spec, device, rows, {})
        self.assertIs(type(first.optimizer), torch.optim.Adam)
        first.advance()
        archive = io.BytesIO()
        save_head(archive, first.model, spec, first.optimizer)
        archive.seek(0)
        optimizer = load_r_adam(archive, 1, shape)
        archive.seek(0)
        frozen = load_head(archive, "R", 1, shape, device)
        next_spec = replace(spec, iteration=2, carry_adam=True)
        next_fit = Fit(next_spec, device, rows, {"R": frozen}, optimizer)
        bias = next_fit.model.head[-1].bias
        prior = first.optimizer.state[first.model.head[-1].bias]
        for key in ("step", "exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(next_fit.optimizer.state[bias][key], prior[key])
        next_fit.advance()
        self.assertEqual(next_fit.optimizer.state[bias]["step"].item(), 2)
