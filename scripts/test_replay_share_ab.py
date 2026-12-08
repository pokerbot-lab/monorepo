import copy
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts import replay_share_ab as ab


class ReplayShareExperimentTest(unittest.TestCase):
    def test_resume_checks_equal_replay_and_unchanged_training_settings(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            root = work / "share-10" / "run-2"
            root.mkdir(parents=True)
            prefix = [{"ref": "s3://pokerlab/runs/run-1/artifacts/1"}, {"ref": "s3://pokerlab/runs/run-1/artifacts/2"}]
            base = {"options": {"Seed": 9, "Steps": 256}, "status": {"run": "run-1", "models": [
                *prefix, {"dataset_stages": [{"kind": "regret", "examples": 60}], "advantage": {"seen": 100}},
            ]}}
            m = copy.deepcopy(base)
            m["options"].update(training_opponent_share=0.1, frozen_prefix={"source_run": "run-1"},
                                advantage_current_replay_cap=60)
            m["status"].update(run="run-2", stage="complete", recovered_generations=2)
            for g in m["status"]["models"][:2]:
                g["ref"] = g["ref"].replace("/run-1/", "/run-2/")
            last = m["status"]["models"][2]
            last["dataset_stages"][0]["examples"] = 120
            last["advantage"]["advantage_replay_cap"] = {"iteration": 3, "current_rows": 120, "max_rows": 60}
            path = root / "manifest.json"
            ab.save(path, m)
            with patch.object(ab, "run_training") as train:
                self.assertEqual(ab.branch("app", "py", work, base, 10), (path, m))
                train.assert_not_called()

            m["options"]["Steps"] = 128
            ab.save(path, m)
            with self.assertRaisesRegex(RuntimeError, "changed training settings"):
                ab.branch("app", "py", work, base, 10)
            m["options"]["Steps"] = 256
            last["advantage"]["seen"] = 99
            ab.save(path, m)
            with self.assertRaisesRegex(RuntimeError, "unmatched replay"):
                ab.branch("app", "py", work, base, 10)

    def test_preflight_does_not_start_on_busy_gpu(self):
        with patch.dict(ab.os.environ, {
            "POKERLAB_POSTGRES_DSN": "test", "POKERLAB_S3_ENDPOINT": "test",
            "POKERLAB_S3_ACCESS_KEY": "test", "POKERLAB_S3_SECRET_KEY": "test",
        }), patch.object(ab.subprocess, "check_output", return_value="3341, 87\n"), \
                patch.object(ab.shutil, "disk_usage") as disk:
            with self.assertRaisesRegex(RuntimeError, "GPU busy"):
                ab.preflight()
            disk.assert_not_called()
