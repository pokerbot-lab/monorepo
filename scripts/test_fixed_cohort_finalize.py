import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.fixed_cohort_finalize import HEADS, LINEUPS, MILESTONES, completed_training_source, describe_history


def small_history():
    history, previous = [], {}
    for it in range(1, 9):
        p = {"fixed_cohort": True, "candidates": [], "next_slots": []}
        for i in range(5):
            line = f"line-{i:02}"
            old = previous.get(line, {})
            heads = {}
            for head in HEADS:
                heads[head] = {
                    "model": {"id": f"{line}-{it}-{head}", "head": head},
                    "lineage_parent_id": old.get(head, ""), "seen": 12 * it, "examples": min(24, 12 * it),
                }
                old[head] = heads[head]["model"]["id"]
            old["replay"] = old.get("replay", []) + [{"rows": 12, "generation": it}]
            m = {
                "id": f"v{it}-{i}", "lineage": line, "regret_replay": old["replay"],
                "dataset_stages": [{"examples": 12, "regret_hand_bands": {}}],
                "advantage": heads["advantage"], "policy": heads["policy"],
                "shadow_value": {"checkpoint": heads["value"], "validation": {"overall": {}}},
                "strategy_rows": 30,
            }
            c = {"member": m}
            if it in MILESTONES:
                value = it / 2 - i
                c["selection_scores"] = [
                    {"lineup": l, "delta_pct_points": value, "delta_pct_points_ci95": [value - 1, value + 1]}
                    for l in LINEUPS
                ]
            previous[line] = old
            p["candidates"].append(c)
            p["next_slots"].append(m["id"])
        history.append({"iteration": it, "population": p, "continuation": "rollout"})
    return {"status": {"stage": "complete", "models": history},
            "options": {"population_fixed_lines": True, "Iterations": 8, "TrainBatch": 64}}


class CohortReportTest(unittest.TestCase):
    def test_complete_manifest_is_available_before_the_launcher_receipt(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            manifest = directory / "run-test" / "manifest.json"
            manifest.parent.mkdir()
            source = small_history()
            manifest.write_text(json.dumps(source))
            self.assertEqual(completed_training_source(directory)[0], manifest)
            source["status"]["stage"] = "train"
            manifest.write_text(json.dumps(source))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                completed_training_source(directory)
            (directory / "training-exit.json").write_text('{"exit_code": 1}')
            with self.assertRaisesRegex(ValueError, "did not finish successfully"):
                completed_training_source(directory)

    def test_report_keeps_all_trajectories_and_provenance(self):
        lines, summary = describe_history(small_history())
        self.assertEqual(len(lines), 5)
        self.assertEqual(list(summary), list(MILESTONES))
        self.assertEqual(summary[8]["positive_point_estimates"], 4)
        self.assertEqual(summary[8]["median_line_delta_pp"], 2)
        self.assertEqual(lines["line-00"][-1]["regret_rows_scan"], 96)
        self.assertEqual(lines["line-00"][-1]["regret_rows_in_reservoir"], 24)

    def test_report_rejects_mixed_heads_and_missing_replay(self):
        source = small_history()
        wrong_head = copy.deepcopy(source)
        wrong_head["status"]["models"][-1]["population"]["candidates"][0]["member"]["policy"]["lineage_parent_id"] = "other-line"
        with self.assertRaisesRegex(ValueError, "mixed heads"):
            describe_history(wrong_head)
        lost_history = source["status"]["models"][-1]["population"]["candidates"][1]["member"]["regret_replay"]
        lost_history.pop(0)
        with self.assertRaisesRegex(ValueError, "prior replay"):
            describe_history(source)
