import unittest

import numpy as np

from .holdout_eval import paired_episode_stats


class TestHoldoutStatistics(unittest.TestCase):
    def test_loss_uses_decision_rows_but_uncertainty_uses_episodes(self):
        before = np.array([4., 1., 3., 2.])
        after = np.array([5., 2., 4., 1.])
        same_hand = paired_episode_stats(before, after, np.array([0, 0, 0, 1]), 4)
        separated = paired_episode_stats(before, after, np.array([0, 1, 2, 3]), 4)
        self.assertEqual(same_hand["before"], 2.5)
        self.assertEqual(same_hand["after"], 3.0)
        self.assertEqual(same_hand["delta"], .5)
        self.assertEqual(separated["delta"], .5)
        self.assertGreater(same_hand["episode_ci95"][1], separated["episode_ci95"][1])

    def test_identical_predictions_have_exact_zero_difference(self):
        values = np.array([5., 1., 0.])
        got = paired_episode_stats(values, values, np.array([0, 0, 2]), 5)
        self.assertEqual(got["delta"], 0.)
        self.assertEqual(got["episode_ci95"], [0., 0.])
