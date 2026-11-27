import unittest

from scripts.population_bench import training_budget


class PopulationBudgetTest(unittest.TestCase):
    def test_counts_only_completed_regret_spans_and_charges_crossover_control(self):
        def member(stages, advantage=True, shadow=True):
            return {"dataset_stages": [{"kind": kind, "roots": n} for kind, n in stages],
                    "policy": {"model": "p"}, "advantage": {"model": "a"} if advantage else None,
                    "shadow_value": {"profile_id": "v"} if shadow else None}
        learner = {"member": member([("regret", 64), ("strategy", 96), ("value", 128)])}
        rejected = {"member": member([("strategy", 96)], advantage=False, shadow=False),
                    "crossover_control": {"model": "control"}}
        g = {"population": {"candidates": [learner] * 5, "births": [rejected]}}
        budget = training_budget([g, g], {"Steps": 256, "policy_steps": 128})
        self.assertEqual(budget["roots"], {"regret": 640, "strategy": 1152, "value": 1280})
        self.assertEqual(budget["baseline_advantage_steps_per_generation"], 1280)
        self.assertEqual(budget["baseline_policy_steps_per_generation"], 896)
        self.assertEqual(budget["optimizer_steps"]["value"], 2560)


if __name__ == "__main__":
    unittest.main()
