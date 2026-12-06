import io
from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from .buffers import Advantage, Buffers, load_buffers, save_buffers
from .dataset import Strategy, Transition
from .fit import AdamWSettings, Fit, Head, Spec, configure_device, load_adamw, load_head, save_head
from .pi_replay import PolicyRows, RecentRows
from .replay import plan_advantage_epochs, plan_one_pass
from .test_vr import sample_observation


CPU = torch.device("cpu")
SMALL = Head(32, 1, 64, 1, 100000)
TARGET = (0., .2, -.3, 0., 0., .1)
STRATEGY = (0., .5, .25, 0., 0., .25)
SHA = "e" * 64


def spec(role, batch=2, limit=3, shape=SMALL):
    optimizer = (None if role == "Pi" else
                 AdamWSettings(.9, .99 if role == "r" else .999, 1e-8, 1e-4 if role == "Q" else 1e-5, 1.))
    return Spec(role, 1, SHA, shape, 17, limit, batch, .001 if optimizer is None else 3e-4,
                microbatch=batch, cold_start=role == "Pi", reference_fit=True, one_pass=True, adamw=optimizer)


def observations(count, events=0):
    for i in range(count):
        x = sample_observation([1, 1, 0, 20, 10, 40] * events)
        x.globals[2] = i + 1
        yield x.SerializeToString()


def critic_replay(raw, live=False):
    replay = Buffers.empty(len(raw), 1, fifo_q=True)
    replay.q.rows = [Transition(x, 0, 1, 0. if live else .2, x if live else b"", x if live else b"", 0)
                     for x in raw]
    replay.q.seen = len(raw)
    return replay


def frozen(device=CPU, shape=SMALL):
    return {role: shape.build(role, device)[0].eval().requires_grad_(False) for role in ("R", "r")}


def pi_replay(raw):
    rows = RecentRows(len(raw))
    for i, x in enumerate(raw):
        rows.put(i, Strategy(x, STRATEGY, 1))
    return PolicyRows([], rows, 0, len(raw))


class TestOnePass(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_selection_cap_tail_and_determinism(self):
        for n, cap, length in ((0, 2, 0), (1, 2, 1), (7, 2, 4), (7, 4, 7)):
            order, sizes, sha = plan_one_pass(n, 2, cap, 17, SHA)
            self.assertEqual(len(order), length)
            self.assertEqual(len(set(order)), length)
            self.assertEqual((order, sizes, sha), plan_one_pass(n, 2, cap, 17, SHA))
        order, _, _ = plan_one_pass(100, 8, 2, 17, SHA)
        self.assertNotEqual(order, plan_one_pass(100, 8, 2, 18, SHA)[0])

    def test_fifo_wrap_keeps_ages_and_modes(self):
        raw = list(observations(5))
        with TemporaryDirectory() as root:
            path = Path(root) / "replay.parquet"
            replay = Buffers.empty(2, 1, fifo_q=True, advantage_capacity=3)
            for t, part in enumerate((raw[:2], raw[2:]), 1):
                q = critic_replay(part)
                replay.update(t, 3, (((x, TARGET), transition) for x, transition in zip(part, q.q.rows)), q_only=True)
                save_buffers(path, replay)
                replay = load_buffers(path, t, (2, 1), ("q", "advantage"), advantage_capacity=3)
            self.assertEqual(replay.advantage.seen, 5)
            self.assertEqual(replay.advantage.rows, [Advantage(x, TARGET, 2) for x in (raw[3], raw[4], raw[2])])
            self.assertEqual(replay.q.seen, 5)
            self.assertEqual({q.q for q in replay.q.rows}, set(raw[-2:]))
            with self.assertRaises(ValueError):
                load_buffers(path, 2, (2, 1))

    def test_adamw_carries_every_head_and_resumes_tail_exactly(self):
        raw = list(observations(5))
        for role in ("R", "r", "Q"):
            with self.subTest(role=role):
                parent = frozen() if role == "Q" else {}
                inputs = critic_replay(raw) if role == "Q" else [Advantage(x, TARGET, 1) for x in raw]
                first = Fit(spec(role), CPU, inputs, parent)
                first.run(lambda _: None, lambda *_: None)
                self.assertEqual((first.steps, first.sampled, first.actual_batch, first.adam_steps()), (3, 5, 1, 3))
                archive = io.BytesIO()
                save_head(archive, first.model, first.spec, first.optimizer)
                archive.seek(0)
                parent[role] = load_head(archive, role, 1, SMALL, CPU)
                carried = replace(first.spec, iteration=2, carry_adam=True, carried_steps=3)
                if role == "r":
                    with self.assertRaisesRegex(ValueError, "this collection"):
                        archive.seek(0)
                        Fit(carried, CPU, inputs, parent, load_adamw(archive, carried))
                    inputs = [replace(row, iteration=2) for row in inputs]

                def second():
                    archive.seek(0)
                    return Fit(carried, CPU, inputs, parent, load_adamw(archive, carried))

                fit = second()
                for key in ("step", "exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(fit.optimizer.state[fit.model.head[-1].bias][key],
                                               first.optimizer.state[first.model.head[-1].bias][key], rtol=0, atol=0)
                fit.advance()
                saved = io.BytesIO()
                fit.checkpoint(saved)
                resumed = second()
                saved.seek(0)
                resumed.restore(saved, 1)
                self.assertEqual(fit.selection, resumed.selection)
                for _ in range(2):
                    self.assertEqual(fit.advance(), resumed.advance())
                self.assertEqual((fit.adam_steps(), fit.grad_norm, fit.clipped),
                                 (6, resumed.grad_norm, resumed.clipped))
                for a, b in zip(fit.model.state_dict().values(), resumed.model.state_dict().values()):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                with self.assertRaises(ValueError):
                    Fit(carried, CPU, inputs, parent)
                if role == "Q":
                    for a, b in zip(fit.target_q.parameters(), resumed.target_q.parameters()):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_old_advantage_is_not_added_again(self):
        x = next(observations(1))
        first = Fit(spec("R"), CPU, [], {})
        self.assertEqual(first.steps, 0)
        previous = first.model.eval().requires_grad_(False)
        opt = first.optimizer.state_dict()
        second = replace(first.spec, iteration=2, carry_adam=True)
        fit = Fit(second, CPU, [Advantage(x, TARGET, 1), Advantage(x, TARGET, 2)], {"R": previous}, opt)
        self.assertAlmostEqual(fit._advantage([Advantage(x, TARGET, 1)], None).item(), 0.)
        self.assertGreater(fit._advantage([Advantage(x, TARGET, 2)], None).item(), 0.)

    def test_league_r_decay_transition_keeps_moments_and_resumes_exactly(self):
        first_spec = replace(spec("r", 2, 24), league_offset=122, advantage_epochs=4)
        first = Fit(first_spec, CPU, [Advantage(x, TARGET, 1) for x in observations(3)], frozen())
        first.run(lambda _: None, lambda *_: None)
        old = first.optimizer.state_dict()
        parent = {"r": first.model.eval().requires_grad_(False)}
        rows = [Advantage(x, TARGET, 2) for x in observations(3)]
        next_spec = replace(first_spec, iteration=2, carry_adam=True, carried_steps=first.adam_steps(),
                            advantage_epochs=8, adamw=replace(first_spec.adamw, decay=1e-4), prior_adamw_decay=1e-5)
        with self.assertRaisesRegex(ValueError, "incompatible VR AdamW"):
            Fit(replace(next_spec, prior_adamw_decay=0.), CPU, rows, parent, old)
        fit = Fit(next_spec, CPU, rows, parent, old)
        self.assertEqual(fit.adam_steps(), first.adam_steps())
        self.assertEqual(fit.optimizer.param_groups[0]["weight_decay"], 1e-4)
        self.assertEqual(old["param_groups"][0]["weight_decay"], 1e-5)
        for key in ("step", "exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(fit.optimizer.state[fit.model.head[-1].bias][key],
                                       first.optimizer.state[first.model.head[-1].bias][key], rtol=0, atol=0)
        resumed = Fit(next_spec, CPU, rows, parent, old)
        fit.advance()
        ckpt = io.BytesIO()
        fit.checkpoint(ckpt)
        ckpt.seek(0)
        resumed.restore(ckpt, 1)
        for _ in range(1, fit.steps):
            self.assertEqual(fit.advance(), resumed.advance())
        self.assertEqual(fit.adam_steps(), first_spec.advantage_epochs * 2 + 16)
        for a, b in zip(fit.model.state_dict().values(), resumed.model.state_dict().values()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_complete_advantage_epochs_keep_tails_and_share_the_first_three(self):
        rows = [Advantage(x, TARGET, 1) for x in observations(7)]
        R = plan_advantage_epochs(rows, 3, 8, 24, 17, SHA)
        r = plan_advantage_epochs(rows, 3, 3, 9, 17, "c" * 64)
        self.assertEqual((R.steps, R.sampled, r.steps, r.sampled), (24, 56, 9, 21))
        self.assertEqual(R.epoch_sha256[:3], r.epoch_sha256)
        self.assertEqual(R.orders[:3], r.orders)
        self.assertNotEqual(R.sha256, r.sha256)
        self.assertGreater(len({tuple(order) for order in R.orders}), 1)
        for i in range(8):
            batches = [R.indices(i * 3 + j) for j in range(3)]
            self.assertEqual([len(x) for x in batches], [3, 3, 1])
            self.assertEqual(sorted(k for b in batches for k in b), list(range(7)))
        self.assertEqual(R, plan_advantage_epochs(rows, 3, 8, 24, 17, SHA))
        self.assertNotEqual(R.epoch_sha256, plan_advantage_epochs(rows[::-1], 3, 8, 24, 17, SHA).epoch_sha256)
        with self.assertRaisesRegex(ValueError, "complete Advantage epochs"):
            plan_advantage_epochs(rows, 3, 8, 23, 17, SHA)
        empty = plan_advantage_epochs([], 3, 8, 24, 17, SHA)
        self.assertEqual((empty.steps, empty.sampled, len(empty.epoch_sha256)), (0, 0, 8))

    def test_fractional_epochs_use_the_same_prefix_and_never_fill_a_tail(self):
        rows = [Advantage(x, TARGET, 1) for x in observations(11)]
        R = plan_advantage_epochs(rows, 3, 6, 26, 17, SHA, tail_fifths=2)
        r = plan_advantage_epochs(rows, 3, 2, 10, 17, "c" * 64, tail_fifths=2)
        self.assertEqual((R.steps, R.sampled, r.steps, r.sampled), (26, 70, 10, 26))
        self.assertEqual(R.epoch_sha256[:2], r.epoch_sha256)
        self.assertEqual(R.prefix_sha256[:3], r.prefix_sha256)
        self.assertEqual(R.orders[:2], r.orders[:2])
        self.assertEqual(R.orders[2][:4], r.orders[2])
        self.assertEqual([len(R.indices(i)) for i in range(22, 26)], [3, 2, 3, 1])
        for fit in (R, r):
            self.assertEqual(len(fit.orders[-1]), len(set(fit.orders[-1])))
        with self.assertRaisesRegex(ValueError, "6\\+2/5"):
            plan_advantage_epochs(rows, 3, 6, 25, 17, SHA, tail_fifths=2)

    def test_resume_inside_fractional_epoch_is_exact(self):
        for role, epochs in (("R", 6), ("r", 2)):
            with self.subTest(role=role):
                shape = replace(spec(role, 3, 26), advantage_epochs=epochs, advantage_tail_fifths=2)
                rows = [Advantage(x, TARGET, 1) for x in observations(11)]
                fit = Fit(shape, CPU, rows, {})
                step = epochs * 4 + 1
                for _ in range(step):
                    fit.advance()
                path = io.BytesIO()
                fit.checkpoint(path)
                path.seek(0)
                resumed = Fit(shape, CPU, rows, {})
                resumed.restore(path, step)
                self.assertEqual(fit.advance(), resumed.advance())
                self.assertEqual((resumed.actual_batch, resumed.step, resumed.adam_steps()), (1, step + 1, step + 1))
                for a, b in zip(fit.model.state_dict().values(), resumed.model.state_dict().values()):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_league_r_caps_only_the_final_label_and_seals_the_cap_on_resume(self):
        teacher = frozen()["R"]
        with torch.no_grad():
            for p in teacher.parameters():
                p.zero_()
            teacher.head[-1].bias.fill_(12.)
        rows = [Advantage(x, (-5., -25., 3., 0., 0., -12.), 1) for x in observations(3)]
        raw = replace(spec("R", 2, 16), advantage_epochs=8, league_offset=122)
        capped = replace(raw, r_target_cap=8.)
        fit = Fit(capped, CPU, rows, {"R": teacher})
        d = 1 / (1 + 122**-2.3)
        want = (12 - (12*d-5))**2 + (12+8)**2 + (12-8)**2 + (12-(12*d-12))**2
        self.assertAlmostEqual(fit._advantage(rows, None).item(), want, places=3)
        self.assertNotIn("r_target_cap", raw.checkpoint_spec())
        self.assertEqual(capped.checkpoint_spec()["r_target_cap"], 8.)
        fit.advance()
        fit.advance()  # Unpadded tail of the first epoch.
        memory = io.BytesIO()
        fit.checkpoint(memory)
        with self.assertRaises(ValueError):
            memory.seek(0)
            Fit(raw, CPU, rows, {"R": teacher}).restore(memory, 2)
        memory.seek(0)
        resumed = Fit(capped, CPU, rows, {"R": teacher})
        resumed.restore(memory, 2)
        for _ in range(2, fit.steps):
            self.assertEqual(fit.advance(), resumed.advance())
        for a, b in zip(fit.model.state_dict().values(), resumed.model.state_dict().values()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        for invalid in (replace(capped, role="r"), replace(capped, league_offset=0),
                        replace(capped, r_target_cap=-8.), replace(capped, r_target_cap=float("nan"))):
            with self.assertRaises(ValueError):
                invalid.validate()

    def test_fresh_r_teacher_is_frozen_and_restore_inside_an_epoch_is_exact(self):
        previous = Fit(spec("R"), CPU, [], {})
        with torch.no_grad():
            previous.model.head[-1].bias.fill_(.25)
        parent = {"R": previous.model.eval().requires_grad_(False)}
        init = [p.clone() for p in parent["R"].parameters()]
        opt = previous.optimizer.state_dict()
        train = replace(spec("R", 3, 24), iteration=2, carry_adam=True, advantage_epochs=8)
        rows = [Advantage(x, TARGET, 2) for x in observations(7)]
        with self.assertRaisesRegex(ValueError, "this collection"):
            Fit(train, CPU, rows + [replace(rows[0], iteration=1)], parent, opt)
        fit = Fit(train, CPU, rows, parent, opt)
        # At iteration 2 d=1/2. Student .25 and teacher contribution .125;
        # a negative fresh advantage is not clamped after addition.
        first_loss = sum((.25 - (.125 + TARGET[a]))**2 for a in (0, 1, 2, 5))
        self.assertAlmostEqual(fit._advantage(rows, None).item(), first_loss, places=6)
        for _ in range(4):  # First batch of the second epoch, before its tail.
            fit.advance()
        path = io.BytesIO()
        fit.checkpoint(path)
        path.seek(0)
        resumed = Fit(train, CPU, rows, parent, opt)
        resumed.restore(path, 4)
        self.assertEqual(resumed.epoch_plan, fit.epoch_plan)
        for _ in range(4, fit.steps):
            self.assertEqual(fit.advance(), resumed.advance())
        self.assertEqual((fit.steps, fit.sampled, fit.actual_batch, fit.adam_steps()), (24, 56, 1, 24))
        for a, b in zip(fit.model.state_dict().values(), resumed.model.state_dict().values()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        for a, b in zip(parent["R"].parameters(), init):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_pi_selects_each_observation_at_most_once(self):
        raw = list(observations(5))
        fit = Fit(spec("Pi"), CPU, pi_replay(raw + raw[:3]), {})
        self.assertEqual((fit.examples, fit.eligible, fit.sampled, fit.steps), (8, 5, 5, 3))
        self.assertEqual({fit.rows[i].observation for i in fit.order}, set(raw))
        self.assertEqual(sum(fit.sizes), 8)
        fit.run(lambda _: None, lambda *_: None)
        self.assertEqual(fit.adam_steps(), 3)


@unittest.skipUnless(os.getenv("POKERLAB_VR_GPU_BATCH_CHECK") == "1", "requires exclusive CUDA access")
class TestProductionBatch(unittest.TestCase):
    def test_full_batch_long_history(self):
        device = configure_device("cuda", 1)
        raw = list(observations(2048, 127))
        main = Head(128, 3, 512, 679809, 679809)
        dims = {"R": main, "r": Head(96, 2, 384, 275137, 275137), "Q": main,
                "Pi": Head(192, 4, 768, 1956097, 1956097)}
        for role, shape in dims.items():
            with self.subTest(role=role):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                inputs = (pi_replay(raw) if role == "Pi" else critic_replay(raw, live=True) if role == "Q"
                          else [Advantage(x, TARGET, 2 if role == "R" else 1) for x in raw])
                s = spec(role, 2048, 1, shape)
                if role in ("R", "r"):
                    epochs = 8 if role == "R" else 3
                    s = replace(s, steps=epochs, advantage_epochs=epochs)
                if role == "R":
                    initial = Fit(s, device, [], {})
                    heads = {"R": initial.model.eval().requires_grad_(False)}
                    parent = initial.optimizer.state_dict()
                    s = replace(s, iteration=2, carry_adam=True)
                else:
                    heads, parent = frozen(device, main) if role == "Q" else {}, None
                fit = Fit(s, device, inputs, heads, parent)
                fit.advance()
                torch.cuda.synchronize()
                print(f"{role}: batch {fit.actual_batch}, peak {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB",
                      flush=True)
                self.assertEqual(fit.actual_batch, 2048)
                del fit, heads


if __name__ == "__main__":
    unittest.main()
