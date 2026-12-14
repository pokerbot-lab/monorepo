import base64
import json
from pathlib import Path
import tempfile
import unittest

import torch

from .hawk_imitate import main, read_teacher
from .hawk_population_gate import promote
from .networks_v3 import build_v3_policy
from .test_hawk_v25 import observation


class PopulationTest(unittest.TestCase):
    def test_generation_two_requires_new_core_and_guards_old_pair(self):
        good = dict(delta_pp=1, ci95_pp=[.5, 1.5])
        scores = {f"{p}-{m}": good for p in ("Main1", "BR1", "Main0", "BR0", "R2", "R1", "BR87", "full97", "train40")
                  for m in ("hu", "three")}
        scores["mixed-three"] = good
        uncertain = dict(delta_pp=.1, ci95_pp=[-.2, .4])
        scores["Main0-hu"] = uncertain
        self.assertTrue(promote(scores, 1))
        for key in ("Main1-three", "BR1-hu"):
            self.assertFalse(promote({**scores, key: uncertain}, 1))
        self.assertFalse(promote({**scores, "BR0-three": dict(delta_pp=-1, ci95_pp=[-1.5, -.5])}, 1))

    def test_imitation_and_group_split(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            path = root/"tours"
            with path.open("w") as f:
                for i in range(10):
                    blob = base64.b64encode(observation(i+1)).decode()
                    print(json.dumps(dict(tour=i, obs=[blob]*2, p=[[0, 1, 0, 0, 0, 0]]*2)), file=f)
            (train, _), (valid, _) = read_teacher(path, 10)
            self.assertEqual(len(valid), 2)
            self.assertFalse(set(valid).intersection(train))
            torch.set_num_threads(2)
            torch.jit.script(build_v3_policy(blocks=1, derived=True)).save(str(root/"init.pt"))
            main([str(path), str(root/"init.pt"), str(root/"fit"), "--tours", "10",
                  "--device", "cpu", "--steps", "4"])
            history = json.loads((root/"fit/history.json").read_text())
            self.assertLess(history[-1]["kl"], history[0]["kl"])
            with path.open("a") as f:
                print(json.dumps(dict(tour=0)), file=f)
            with self.assertRaises(ValueError):
                read_teacher(path, 11)

    def test_no_promotion_for_specialist(self):
        good = dict(delta_pp=1, ci95_pp=[.5, 1.5])
        scores = {f"{p}-{m}": good for p in ("Main0", "BR0", "R2", "R1", "BR87", "full97", "train40")
                  for m in ("hu", "three")}
        self.assertTrue(promote(dict(scores, **{"mixed-three": good})))
        for key in ("BR0-hu", "Main0-three", "train40-hu", "mixed-three"):
            self.assertFalse(promote(dict(scores, **{key: dict(delta_pp=-1, ci95_pp=[-1.5, -.5])})))
