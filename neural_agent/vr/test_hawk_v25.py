import base64
import json
import tempfile
import unittest
from pathlib import Path

import torch

from ..proto.lab_pb2 import Observation
from .hawk_v25 import grow, main, target
from .hawk_v25_gate import compare
from .networks_v3 import build_v3_policy
from .observations import collate


def observation(rank):
    g = [0, 3, 1, 0, 120, 0, 10, 20, 30, 20, 20, 20, 0, 1, 2, 1500,
         500, 0, 0, 3, 490, 10, 10, 3, 480, 20, 20, 3, 40, 45, 70, 500]
    return Observation(globals=g, cards=[rank, 13, 0, 0, 0, 0, 0], legal=63,
                       exact_blind_clock=True).SerializeToString()


class V25Test(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_identity_extension_and_gradient(self):
        base = build_v3_policy().eval()
        torch.nn.init.normal_(base.head[-1].weight, std=0.03)
        x = collate([observation(1), observation(10)], "cpu")
        extended = grow(base)
        before = base(*x).detach()
        after = extended(*x)
        torch.testing.assert_close(before, after)
        after[:, 0].sum().backward()
        self.assertGreater(extended.encoder.encoder.layers[7].ffn.out.weight.grad.abs().sum(), 0)

    def test_profitable_call_and_uncertainty(self):
        p = torch.tensor([[.5, .5, 0.]])
        q = torch.tensor([[.4, .42, 0.]])
        legal = p > 0
        def update(var):
            return target(p, q, torch.full_like(p, var), torch.tensor([[2.]]), legal, .045)[0]
        clean, noisy = update(0.), update(.0084)
        self.assertAlmostEqual(float(clean[1]), .60931754, places=5)
        self.assertTrue(.5 < noisy[1] < clean[1])
        self.assertEqual(float(noisy[2]), 0.)

    def test_paired_gate_matches_groups_not_individual_games(self):
        d = dict(seed=77, rotations=3, tournaments=98304, heads_up=False, equal_hu=False,
                 stack_pool=None, hu_bank="", paired=True, wins=32768, win_rate=1/3,
                 players=[dict(path=p, profit_chips=0) for p in ("old", "A2", "A2")],
                 group_wins=[1]*32768)
        snapshot = dict(d, wins=32769, win_rate=32769/98304, group_wins=[2]+[1]*32767)
        result = compare(d, snapshot)
        self.assertAlmostEqual(result["delta_pp"], 100/98304)
        self.assertAlmostEqual(result["se_pp"], result["delta_pp"])
        with self.assertRaises(ValueError):
            compare(d, dict(snapshot, seed=78))

    def test_fixed_steps_tour_split_and_export(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model = torch.jit.script(build_v3_policy(blocks=1)).eval()
            model.save(str(root/"base.pt"))
            with (root/"decisions-0.jsonl").open("w") as f:
                for i in range(20):
                    r = dict(obs=base64.b64encode(observation(i%12+1)).decode(),
                             tour=i, p=[1/6]*6, q=[.2, .3, .35, .4, .41, .5],
                             adv_var=[.01]*6, ess=12, street=0, hu=False)
                    print(json.dumps(r), file=f)
            out = root/"train"
            main([str(root/"base.pt"), str(out), "--rows", td, "--roots", "18", "--batch", "4",
                  "--anchor-batch", "2", "--steps", "3", "--device", "cpu"])
            record = json.loads((out/"history.json").read_text())[-1]
            self.assertEqual((record["step"], record["holdout_rows"]), (3, 2))
            self.assertAlmostEqual(record["lr"], 3.5e-5/4)
            m = torch.jit.load(str(out/"model.pt"))
            self.assertTrue(m(*collate([observation(2)], "cpu"))[0,5] > 1/6)
