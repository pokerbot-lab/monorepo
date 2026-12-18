import json
from pathlib import Path
import tempfile
import unittest

from .hawk_br6 import RULES, assess, quality


class BR6Test(unittest.TestCase):
    def test_only_greedy_head_to_head_controls_promotion(self):
        def arena(label, model, opponent, mode, seed, mask):
            r = 2 if mode == "hu" else 3
            wins = 1 + int(model == "new" and (mask != 7 or mode == "three"))
            return dict(argmax_mask=mask, seed=seed, rules_id=RULES, heads_up=r == 2,
                        players=[dict(path=p, profit_chips=0) for p in (model, opponent, opponent)],
                        rotations=r, tournaments=98304, wins=wins*(98304//r), win_rate=wins/r,
                        group_wins=[wins]*(98304//r), paired=True, equal_hu=False, stack_pool=None, hu_bank="")

        result = assess(arena, "old", "new", "main", False)
        self.assertFalse(result["promote"])
        self.assertEqual(len(result["arenas"]), 8)
        self.assertEqual(result["arenas"]["hu-mask7"]["edge_pp"], 0)
        self.assertEqual(result["arenas"]["hu-mask6"]["delta_pp"], 50)

    def test_effective_worlds_report(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            (d/"decisions-test.jsonl").write_text("".join(
                json.dumps(dict(ess=x, street=3, hu=True))+"\n" for x in [1, 4, 64]))
            self.assertEqual(quality(d, 3, 64)["hu3"], dict(n=3, median=4, below4=1/3))
            with self.assertRaises(ValueError):
                quality(d, 3, 32)
