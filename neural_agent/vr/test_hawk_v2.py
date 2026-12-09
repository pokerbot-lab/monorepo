import base64
import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .hawk_math import age_weights, br_target, masked_cross_entropy, mirror_target, policy_entropy, regret_target, rnad_target
from .hawk_replay import Reservoir, iter_rows, load_reservoir


class HawkMathTest(unittest.TestCase):
    def setUp(self):
        self.probs = torch.tensor([[0.6, 0.4, 0.0, 0.0, 0.0, 0.0]])
        self.legal = torch.tensor([[True, True, False, False, False, False]])
        self.adv = torch.tensor([[1.0, -1.0, 9.0, 9.0, 9.0, 9.0]])

    def test_mirror_target_masks_illegal_actions(self):
        target = mirror_target(self.probs, self.adv, self.legal, 0.01, torch.tensor(1.0))
        self.assertAlmostEqual(float(target.sum()), 1.0, places=6)
        self.assertEqual(float(target[0, 2:].sum()), 0.0)
        self.assertGreater(float(target[0, 0]), float(target[0, 1]))

    def test_regret_target_masks_illegal_and_prefers_positive(self):
        target = regret_target(self.adv, self.legal)
        self.assertAlmostEqual(float(target.sum()), 1.0, places=6)
        self.assertEqual(float(target[0, 2:].sum()), 0.0)
        self.assertGreater(float(target[0, 0]), float(target[0, 1]))
        negative = torch.tensor([[-1.0, -2.0, 0.0, 0.0, 0.0, 0.0]])
        uniform = regret_target(negative, self.legal)
        self.assertAlmostEqual(float(uniform[0, 0]), 0.5)

    def test_br_target_masks_illegal_actions(self):
        target = br_target(self.adv, self.legal, 0.05)
        self.assertAlmostEqual(float(target.sum()), 1.0, places=6)
        self.assertEqual(float(target[0, 2:].sum()), 0.0)
        self.assertGreater(float(target[0, 0]), float(target[0, 1]))

    def test_rnad_target_reduces_to_mirror_without_anchor(self):
        mirror = mirror_target(self.probs, self.adv, self.legal, 0.01, torch.tensor(1.0))
        target = rnad_target(self.probs, self.adv, self.legal, 0.01, torch.tensor(1.0), self.probs, 0.0)
        self.assertTrue(torch.allclose(mirror, target, atol=1e-7))

    def test_rnad_target_pulls_toward_reg(self):
        mirror = mirror_target(self.probs, self.adv, self.legal, 0.01, torch.tensor(1.0))
        reg = torch.tensor([[0.1, 0.9, 0.0, 0.0, 0.0, 0.0]])
        target = rnad_target(self.probs, self.adv, self.legal, 0.01, torch.tensor(1.0), reg, 0.1)
        self.assertAlmostEqual(float(target.sum()), 1.0, places=6)
        self.assertLess(float(target[0, 0]), float(mirror[0, 0]))

    def test_cross_entropy_does_not_multiply_zero_by_inf(self):
        logp = torch.tensor([[-0.1, -2.0, -torch.inf, -torch.inf, -torch.inf, -torch.inf]])
        target = torch.tensor([[0.9, 0.1, 0.0, 0.0, 0.0, 0.0]])
        loss = masked_cross_entropy(target, logp, self.legal)
        self.assertTrue(torch.isfinite(loss).all())

    def test_entropy_ignores_illegal_actions(self):
        entropy = policy_entropy(self.probs, self.legal)
        expected = -(0.6 * torch.log(torch.tensor(0.6)) + 0.4 * torch.log(torch.tensor(0.4)))
        self.assertAlmostEqual(float(entropy[0]), float(expected), places=5)

    def test_age_weights_are_monotonic(self):
        weights = age_weights(torch.tensor([1.0, 5.0, 10.0]), 10)
        self.assertTrue(weights[0] < weights[1] < weights[2])
        self.assertAlmostEqual(float(weights[2]), 1.0, places=6)


class HawkReplayTest(unittest.TestCase):
    def test_reservoir_is_bounded_and_keeps_iterations(self):
        r = Reservoir(capacity=10, seed=7)
        for i in range(100):
            r.add(b"observation", (0.0,) * 6, i // 10)
        self.assertEqual(len(r.rows), 10)
        self.assertEqual(r.seen, 100)
        self.assertEqual(r.max_iteration, 9)

    def test_jsonl_rows_carry_iteration(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            path.write_text(json.dumps({
                "o": base64.b64encode(b"state").decode(),
                "a": [0.0, 1.0, -1.0, 0.0, 0.0, 0.0],
                "i": 4,
            }) + "\n")
            rows = list(iter_rows(path))
        self.assertEqual(rows, [(b"state", (0.0, 1.0, -1.0, 0.0, 0.0, 0.0), 4)])

    def test_parquet_rows_are_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.parquet"
            table = pa.table({
                "observation": [b"state"],
                "target": [[0.0, 1.0, -1.0, 0.0, 0.0, 0.0]],
                "iteration": [6],
            })
            pq.write_table(table, path)
            reservoir = load_reservoir(path, 100, 1)
        self.assertEqual(reservoir.rows, [(b"state", (0.0, 1.0, -1.0, 0.0, 0.0, 0.0), 6)])


if __name__ == "__main__":
    unittest.main()
