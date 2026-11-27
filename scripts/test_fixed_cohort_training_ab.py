import unittest
from pathlib import Path

from scripts.fixed_cohort_training_ab import arm_command


class CohortABPlanTest(unittest.TestCase):
    def test_pilot_arms_advance_one_change_at_a_time(self):
        original = ["old", "run", "--population-fixed-lines", "--population-average-policy",
                    "--population-late-coverage", "--exact-blind-clock", "--train-batch", "64"]
        for flag in ("--out", "--seed", "--iterations", "--population-replay", "--roots", "--strategy-roots",
                     "--steps", "--policy-steps", "--eval-seeds", "--http", "--timeout", "--resident-checkpoints",
                     "--advantage-opening-start", "--advantage-opening-quota"):
            original.extend([flag, "old-value"])
        before = original.copy()
        control, stable, common = [arm_command(Path("new"), original, Path("run"), 12, a, b)
                                   for a, b in ((False, False), (True, False), (True, True))]
        self.assertEqual(original, before)
        self.assertEqual(stable, control + ["--stable-advantage-inference"])
        self.assertEqual(common, stable + ["--common-rollout-rng"])
        self.assertEqual(common[common.index("--train-batch") + 1], "64")
        self.assertEqual(common[common.index("--iterations") + 1], "2")
        self.assertEqual(common[common.index("--advantage-opening-quota") + 1], "0")
        with self.assertRaisesRegex(ValueError, "requires the already matched"):
            arm_command(Path("new"), original, Path("run"), 12, False, True)
