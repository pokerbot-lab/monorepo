import io
import unittest

import torch
from torch import nn

from .losses import predictive_policy
from .playground_export import BUNDLE, OBSERVATION, OUTPUT, PlaygroundHeads, export_discount


class FixtureHead(nn.Module):
    def __init__(self, scores):
        super().__init__()
        self.register_buffer("scores", torch.tensor(scores))

    def forward(self, cards, g, events, padding, legal):
        return self.scores[cards[:, 0]].masked_fill(~legal, 0)


class TestPlaygroundExport(unittest.TestCase):
    def test_league_discount_uses_source_clock(self):
        manifest = dict(bundle=BUNDLE, observation=OBSERVATION, output=OUTPUT,
                        iteration=8, agent=1, cfr_offset=122, policy_iteration=131, alpha=2.3)
        self.assertEqual(export_discount(manifest), 1. / (1. + 130 ** -2.3))
        with self.assertRaises(ValueError):
            export_discount(dict(manifest, policy_iteration=9))
        with self.assertRaises(ValueError):
            export_discount(dict(manifest, agent=0))
        legacy = dict(manifest, agent=0, cfr_offset=0, policy_iteration=9)
        self.assertEqual(export_discount(legacy), 1. / (1. + 8 ** -2.3))

    def test_roundtrip_matches_signed_vr_fallback_and_positive_mass(self):
        cumulative = FixtureHead([[-1., -2., -3., 90., 0., 0.], [4., 0., -3., 90., 0., 0.]])
        instant = FixtureHead([[-4., -1., -1., 90., 0., 0.], [-1., 2., -1., 90., 0., 0.]])
        graph = torch.jit.script(PlaygroundHeads(cumulative, instant, .5).eval())
        file = io.BytesIO()
        torch.jit.save(graph, file)
        file.seek(0)
        graph = torch.jit.load(file)
        legal = torch.tensor([[True, True, True, False, False, False]] * 2)
        batch = (torch.tensor([[0], [1]]), torch.zeros((2, 32)),
                 torch.zeros((2, 0, 6), dtype=torch.long), torch.zeros((2, 0), dtype=torch.bool), legal)
        R, r = cumulative(*batch), instant(*batch)
        for value, expected in ((graph(*batch), r), (graph.r_only(*batch), torch.zeros_like(r))):
            torch.testing.assert_close(value, predictive_policy(R, expected, legal, 2, 2.3), rtol=0, atol=0)
        self.assertEqual(graph(*batch)[0].tolist(), [0., .5, .5, 0., 0., 0.])
