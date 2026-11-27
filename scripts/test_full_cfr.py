import unittest

from scripts.full_cfr import LINEUPS, passes_holdout, selection_rank, summarize


class FullCFRSelectionTest(unittest.TestCase):
    def test_holdout_needs_mean_gain_and_noninferiority_on_every_lineup(self):
        def scores(delta, half):
            return [
                {"lineup": name, "delta_pct_points": d, "delta_pct_points_ci95": [d - half, d + half]}
                for name, d in zip(LINEUPS, delta)
            ]

        self.assertTrue(passes_holdout(summarize(scores([1.0] * 6, 1.0))))
        self.assertFalse(passes_holdout(summarize(scores([0.1] * 6, 1.0))))
        self.assertFalse(passes_holdout(summarize(scores([2.0] * 5 + [-1.1], 1.0))))
        with self.assertRaisesRegex(ValueError, "lineups"):
            summarize(list(reversed(scores([1.0] * 6, 1.0))))

    def test_selection_rejects_a_large_lineup_regression_even_with_higher_mean(self):
        self.assertGreater(selection_rank({"worst_delta_pp": -1.5, "mean_delta_pp": 1}),
                           selection_rank({"worst_delta_pp": -2.1, "mean_delta_pp": 6}))
        self.assertGreater(selection_rank({"worst_delta_pp": -1.8, "mean_delta_pp": 1}),
                           selection_rank({"worst_delta_pp": -1.0, "mean_delta_pp": 0}))


if __name__ == "__main__":
    unittest.main()
