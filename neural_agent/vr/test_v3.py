import unittest

import torch

from .networks_v3 import build_v3_policy


class V3ArchitectureTest(unittest.TestCase):
    def test_parameter_budget_and_scripted_forward(self):
        model = build_v3_policy()
        count = sum(p.numel() for p in model.parameters())
        self.assertGreater(count, 3_200_000)
        self.assertLess(count, 3_600_000)
        names = {name for name, _ in model.named_parameters()}
        self.assertIn("encoder.card_id.weight", names)
        self.assertIn("encoder.encoder.layers.3.ffn.gate.weight", names)
        self.assertIn("feature_projection.weight", names)
        self.assertIn("head.0.weight", names)

        batch, length = 2, 5
        cards = torch.randint(1, 53, (batch, 7))
        g = torch.zeros(batch, 32)
        g[:, 1] = 3
        g[:, 7] = 20
        g[:, 15] = 1500
        g[:, 16:28] = torch.tensor([500, 0, 0, 0, 500, 0, 20, 0, 500, 0, 10, 0], dtype=torch.float32)
        g[:, 28:32] = 70
        events = torch.zeros(batch, length, 6, dtype=torch.int64)
        padding = torch.ones(batch, length, dtype=torch.bool)
        legal = torch.zeros(batch, 6, dtype=torch.bool)
        legal[:, :3] = True
        model.eval()
        with torch.inference_mode():
            eager = model(cards, g, events, padding, legal)
            scripted = torch.jit.script(model)(cards, g, events, padding, legal)
        self.assertEqual(tuple(eager.shape), (batch, 6))
        self.assertTrue(torch.allclose(eager, scripted, atol=1e-6))
        self.assertTrue(torch.allclose(eager.sum(1), torch.ones(batch), atol=1e-6))

    def test_derived_block_is_zero_padded_equivalence(self):
        from .hawk_widen import widen_state

        torch.manual_seed(3)
        base = torch.jit.script(build_v3_policy()).eval()
        wide = widen_state(base).eval()

        batch, length = 4, 6
        cards = torch.randint(1, 53, (batch, 7))
        g = torch.zeros(batch, 32)
        g[:, 1] = 3
        g[:, 7] = 20
        g[:, 15] = 1500
        g[:, 8] = 137
        g[:, 9] = 40
        g[:, 11] = 20
        g[:, 16:28] = torch.tensor([500, 0, 0, 0, 500, 0, 20, 0, 500, 0, 10, 0], dtype=torch.float32)
        g[:, 28:32] = 70
        events = torch.zeros(batch, length, 6, dtype=torch.int64)
        padding = torch.ones(batch, length, dtype=torch.bool)
        legal = torch.zeros(batch, 6, dtype=torch.bool)
        legal[:, :3] = True
        with torch.inference_mode():
            self.assertTrue(torch.allclose(base(cards, g, events, padding, legal),
                                           wide(cards, g, events, padding, legal), atol=1e-6))

    def test_derived_features_are_finite_and_scale_free(self):
        from .networks_v3 import DERIVED, derived_features

        g = torch.zeros(2, 32)
        g[:, 1] = 3
        g[:, 7] = 20
        g[:, 15] = 1500
        g[:, 8] = 137
        g[:, 9] = 40
        g[:, 11] = 20
        g[:, 16:28] = torch.tensor([500, 0, 0, 0, 500, 0, 20, 0, 500, 0, 10, 0], dtype=torch.float32)
        f = derived_features(g)
        self.assertEqual(tuple(f.shape), (2, DERIVED))
        self.assertTrue(torch.isfinite(f).all())
        self.assertTrue(((f[:, :13] >= -1) & (f[:, :13] <= 2)).all())


if __name__ == "__main__":
    unittest.main()
