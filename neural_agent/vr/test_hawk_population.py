import base64
import json
from pathlib import Path
import tempfile
import unittest

import torch

from .hawk_imitate import main, read_teacher
from .hawk_population_gate import opponents, promote
from .hawk_v28 import accepted_response
from .hawk_v25_gate import compare
from .networks_v3 import build_v3_policy
from .test_hawk_v25 import observation


class PopulationTest(unittest.TestCase):
    def test_main3_waits_for_verified_br_results(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td)
            folder = src / "br-2"
            folder.mkdir()
            for passes in (True, False):
                scores = {}
                for mode, rotations in (("hu", 2), ("three", 3)):
                    rows = []
                    for i in (1, 2):
                        wins = int(i == 2 and (passes or mode == "three"))
                        groups = [wins] * (98304 // rotations)
                        players = [dict(path=str(src / f"{p}.pt"), profit_chips=0)
                                   for p in (f"BR{i}", "Main2", "Main2")]
                        row = dict(players=players, heads_up=mode == "hu", equal_hu=False,
                                   rules_id="spin-gold-3max-4x-live-v1", seed=rotations,
                                   stack_pool=None, hu_bank="", tournaments=98304, paired=True,
                                   rotations=rotations, wins=sum(groups), group_wins=groups,
                                   win_rate=sum(groups)/98304)
                        (folder/f"BR{i}-{mode}.json").write_text(json.dumps(row))
                        rows.append(row)
                    scores[mode] = compare(*rows)
                gate = folder / "gate.json"
                gate.write_text(json.dumps(dict(promote=passes, arenas=scores)))
                self.assertEqual(accepted_response(src), "BR2" if passes else "BR1")
                gate.write_text(json.dumps(dict(promote=not passes, arenas=scores)))
                with self.assertRaises(ValueError):
                    accepted_response(src)

    def test_main3_checks_the_accepted_exploiter(self):
        for retain in (False, True):
            core, history = opponents(2, retain)
            expected = "BR1" if retain else "BR2"
            self.assertEqual(core, ("Main2", expected))
            self.assertEqual(len(set(core + history)), 10 if retain else 11)
            self.assertEqual("BR2" in core + history, not retain)
            scores = {f"{p}-{m}": dict(delta_pp=1, ci95_pp=[.5, 1.5])
                      for p in core + history for m in ("three", "hu")}
            self.assertTrue(promote(scores, 2, retain))
            scores[f"{expected}-hu"] = dict(delta_pp=.1, ci95_pp=[-.1, .3])
            self.assertFalse(promote(scores, 2, retain))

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
