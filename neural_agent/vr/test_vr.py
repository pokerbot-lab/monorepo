import io
from tempfile import TemporaryDirectory
from threading import Event
import unittest

import torch

from ..proto.lab_pb2 import Observation
from . import vr_pb2 as pb
from .buffers import Buffers, Ring, load_buffers, save_buffers
from .dataset import Transition
from .fit import AdamWSettings, Fit, Head, Spec
from .losses import (advantage_loss, critic_loss, critic_target,
                      cumulative_target, predictive_policy)
from .networks import build_head
from .observations import collate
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

    def test_production_heads(self):
        dims = {
            "R": (128, 3, 512, 679809, 679809),
            "r": (96, 2, 384, 275137, 275137),
            "Q": (128, 3, 512, 679809, 679809),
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

    def test_wire_view_validation(self):
        raw = sample_observation()
        with self.assertRaises(ValueError):
            collate([raw.SerializeToString()], "cpu", relative_actors=[3])
        raw.exact_blind_clock = False
        with self.assertRaises(ValueError):
            collate([raw.SerializeToString()], "cpu")

    def test_fifo_replay_round_trip_and_wrap(self):
        source = Buffers.empty(3, 5)
        rows = [Transition(bytes([i]), 0, 1, .1, b"", b"", 0) for i in range(1, 7)]
        source.update(1, ((None, r) for r in rows[:3]))
        source.update(2, ((None, r) for r in rows[3:5]))
        binary = io.BytesIO()
        save_buffers(binary, source)
        recovered = load_buffers(binary, 2, (3, 5))
        self.assertIsInstance(recovered.q, Ring)
        self.assertEqual(recovered.q.seen, 5)
        self.assertEqual(recovered.q.rows, [rows[3], rows[4], rows[2]])
        recovered.update(3, [(None, rows[-1])])
        self.assertEqual(recovered.q.rows, rows[3:])
        with self.assertRaisesRegex(ValueError, "capacity or count"):
            load_buffers(binary, 2, (2, 5))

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
        replay = Buffers.empty(102, 1)
        replay.q.rows, replay.q.seen = [terminal, continuation] * 51, 102
        fresh = {"R": Scores([0., 2., 0., 0., 0., 0.]).eval(),
                 "r": Scores([0., 0., .5, 0., 0., 0.]).eval()}
        spec = Spec("Q", 1, "d" * 64, architecture, 17, 51, 2, .001,
                    microbatch=2, adamw=AdamWSettings(.9, .999, 1e-8, 1e-4, 1.))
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
