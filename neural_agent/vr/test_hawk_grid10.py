import json
from pathlib import Path
import tempfile
import unittest

import torch

from .hawk_grid10 import Grid10Policy, migrate, widen
from .hawk_daemon import Pool
from .hawk_population_gate import opponents
from .hawk_v25_gate import compare
from .hawk_v29 import RULES, response_for_main
from .networks_v3 import build_v3_policy
from .observations import collate
from .test_hawk_v25 import observation
from ..proto.lab_pb2 import Observation


class Grid10Test(unittest.TestCase):
    def test_inference_batch_limit(self):
        sizes = []
        def policy(x, legal):
            sizes.append(len(x))
            return x.float()
        x = torch.arange(35).reshape(5, 7)
        result = Pool("cpu", max_batch=2).predict(policy, (x, x.bool()))
        self.assertEqual(sizes, [2, 2, 1])
        torch.testing.assert_close(result, x.float())

    def test_wider_ffn_preserves_output_and_learns(self):
        torch.set_num_threads(2)
        old = Grid10Policy()
        wide = widen(torch.jit.script(old))
        x = torch.randn(12, 256)
        for a, b in zip(old.encoder.encoder.layers, wide.encoder.encoder.layers):
            torch.testing.assert_close(a.ffn(x), b.ffn(x))
            b.ffn(x).sum().backward()
            self.assertEqual(b.ffn.out.weight.shape, (256, 800))
            self.assertGreater(b.ffn.out.weight.grad[:, 688:].abs().sum().item(), 0)

    def test_legacy_archive_restricts_only_its_own_choices(self):
        torch.set_num_threads(2)
        old = torch.jit.script(build_v3_policy(blocks=1)).eval()
        a = Observation.FromString(observation(4))
        a.history.extend([1, 2, 0, 50, 40, 70])
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory)/"old.pt")
            old.save(path)
            pool = Pool("cpu")
            before = pool.infer(path, [a.SerializeToString()])[0]
            a.globals.extend([0, 53, 50, 95])
            a.legal |= 896
            self.assertEqual(pool.infer(path, [a.SerializeToString()])[0], before+[0.]*4)

    def test_main4_acceptance_retention_and_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            w = Path(directory)/"main-3"
            out = w/"br-3"
            out.mkdir(parents=True)
            for better, edge in ((True, True), (False, True), (False, False)):
                scores = {}
                for mode, rot, seed in (("three", 3, 42000000), ("hu", 2, 42100000)):
                    rows = []
                    for tag, source in (("BR2", w.parent/"generation-2/BR2.pt"),
                                        ("BR3", out/"round-3/train/model.pt")):
                        groups = [1 + int(edge and (tag == "BR3" or not better))]*(98304//rot)
                        row = dict(rules_id=RULES, seed=seed, rotations=rot, tournaments=98304,
                                   paired=True, heads_up=rot==2, equal_hu=False, stack_pool=None,
                                   hu_bank="", wins=sum(groups), win_rate=sum(groups)/98304,
                                   players=[dict(path=str(p), profit_chips=0)
                                            for p in (source, w/"Main3.pt", w/"Main3.pt")],
                                   group_wins=groups)
                        (out/f"{tag}-{mode}.json").write_text(json.dumps(row))
                        rows.append(row)
                    scores[mode] = compare(*rows)
                (out/"gate.json").write_text(json.dumps(dict(promote=better, arenas=scores)))
                if not edge:
                    with self.assertRaisesRegex(ValueError, "BR edge"):
                        response_for_main(w)
                    continue
                br = response_for_main(w)
                core, history = opponents(3, not better)
                self.assertEqual(core, ("Main3", br))
                self.assertEqual("BR2" in history, better)
                self.assertEqual(len(set(core+history)), 12+int(better))

    def test_split_preserves_families_and_learns_high_slots(self):
        torch.set_num_threads(2)
        old = build_v3_policy(derived=True, blocks=8).eval()
        torch.nn.init.normal_(old.head[-1].weight, std=.02)
        wide = torch.jit.script(migrate(old))
        a = Observation.FromString(observation(4))
        a.globals.extend([0, 53, 50, 95])
        a.legal |= 896
        b = Observation.FromString(observation(7))
        b.globals.extend([0]*4)
        b.legal = 3
        x = collate([o.SerializeToString() for o in (a, b)], "cpu")
        with torch.no_grad():
            p = old(x[0], x[1][:, :32], x[2], x[3], x[4][:, :6])
        q = wide(*x)
        torch.testing.assert_close(q[:, [0, 1, 5]], p[:, [0, 1, 5]])
        torch.testing.assert_close(q.sum(1), torch.ones(2))
        torch.testing.assert_close(q[0, 6:].sum(), .05*p[0, 2:5].sum())
        self.assertFalse(q[~x[-1]].any())
        (-q[0, 9].log()).backward()
        self.assertGreater(wide.encoder.slot.weight.grad[9].abs().sum(), 0)
        self.assertGreater(wide.split.weight.grad.abs().sum(), 0)
        self.assertTrue(all(torch.isfinite(v.grad).all() for v in wide.parameters() if v.grad is not None))
