import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .hawk_v28 import train
from .hawk_v29 import main, RULES


class ResponseTest(unittest.TestCase):
    def test_packed_reuses_latest_shards_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp)/"main-4"
            folder = w/"round-1"
            (folder/"rows-fast").mkdir(parents=True)
            (w/"rules.json").write_text(json.dumps(dict(grid10=True, id=RULES)))
            def collect(cmd, **kwargs):
                self.assertEqual(cmd[0], w/"hawk-collect-packed")
                for flag, value in (("--out", folder/"rows-packed"), ("--reuse-decisions", folder/"rows-fast"),
                                    ("--workers", "512"), ("--price-lanes", "1536"), ("--range-particles", "32"),
                                    ("--runouts", "24"), ("--river-depth", "6"), ("--seed", "290011")):
                    self.assertEqual(cmd[cmd.index(flag)+1], value)
                raise StopIteration
            with patch.dict(os.environ, HAWK_POOL_SOCKET="test", HAWK_POOL_PACKED="1"), \
                    patch("neural_agent.vr.hawk_v28.subprocess.run", side_effect=collect), \
                    self.assertRaises(StopIteration):
                train(w, "BR2", grid10=True, resume=True)

    def test_resume_uses_previous_wta_and_only_first_round_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp)/"main-4"
            folder = w/"round-1"
            (folder/"rows").mkdir(parents=True)
            (folder/"collect.log").write_text("original")
            (w/"rules.json").write_text(json.dumps(dict(grid10=True, id=RULES)))
            def collect(cmd, **kwargs):
                self.assertEqual(cmd[0], w/"hawk-collect-fast")
                self.assertEqual(cmd[cmd.index("--reuse-decisions")+1], folder/"rows")
                self.assertEqual(cmd[cmd.index("--out")+1], folder/"rows-fast")
                self.assertEqual(cmd[cmd.index("--wta-net")+1], w/"wta.json")
                self.assertEqual(cmd[cmd.index("--seed")+1], "290011")
                raise StopIteration
            with patch.dict(os.environ, HAWK_POOL_SOCKET="test", HAWK_POOL_PACKED="0"), \
                    patch("neural_agent.vr.hawk_v28.subprocess.run", side_effect=collect), \
                    self.assertRaises(StopIteration):
                train(w, "BR2", grid10=True, resume=True)
            self.assertEqual((folder/"collect.log").read_text(), "original")

    def test_direct_main4_then_br4(self):
        for passed in (True, False):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                w = root/"main-4"
                w.mkdir()
                (w/"rules.json").write_text(json.dumps(dict(grid10=True, id=RULES)))
                (root/"generation-2").mkdir()
                calls = []

                def simulate(cmd, **kwargs):
                    if cmd[0] == w/"hawk-collect":
                        calls.append(cmd)
                    elif cmd[0] == w/"hawk-arena":
                        label = cmd[cmd.index("--label")+1]
                        if label.startswith("BR"):
                            self.assertTrue(passed)
                            self.assertEqual(cmd[cmd.index("--players")+1].split(",")[1:], [str(w/"Main4.pt")]*2)
                            raise StopIteration
                    elif "neural_agent.vr.hawk_v25" in cmd:
                        folder = cmd[cmd.index("--rows")-1]
                        folder.mkdir()
                        (folder/"model.pt").write_bytes(b"trained")

                def gate(folder, generation, retain):
                    self.assertEqual((generation, retain), (3, True))
                    (folder/"gate.json").write_text(json.dumps(dict(promote=passed)))
                    return passed

                with patch.dict(os.environ, HAWK_POOL_SOCKET="test"), \
                        patch("neural_agent.vr.hawk_v29.freeze") as freeze, \
                        patch("neural_agent.vr.hawk_v28.gate", side_effect=gate), \
                        patch("neural_agent.vr.hawk_v28.subprocess.run", side_effect=simulate):
                    if passed:
                        with self.assertRaises(StopIteration):
                            main(root, "main4-br4")
                    else:
                        main(root, "main4-br4")
                    self.assertIn(root/"main-3/BR2-grid10.pt", freeze.call_args.args[1])
                self.assertIn("--retain-br2", calls[0])
                self.assertEqual(calls[0][calls[0].index("--model")+1], root/"generation-3/Main3.pt")
                self.assertEqual(len(calls), 8 if passed else 4)
                if passed:
                    self.assertEqual(calls[4][calls[4].index("--model")+1], root/"generation-3/BR2-grid10.pt")
                    self.assertEqual(calls[4][calls[4].index("--a2")+1], w/"Main4.pt")

    def test_fixed_target_and_no_promotion_when_only_hu_improves(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp) / "main-3"
            (w / "assessment").mkdir(parents=True)
            (w / "assessment/gate.json").write_text('{"promote":true,"full_gate_completed":false}')
            (w / "br-3").mkdir()
            main = w / "Main3.pt"
            main.write_bytes(b"fixed")
            sources = []

            def simulate(cmd, **kwargs):
                if cmd[0] == w / "hawk-collect":
                    self.assertEqual(cmd[cmd.index("--a2")+1], main)
                    self.assertEqual(cmd[cmd.index("--opponents")+1], "v2")
                    sources.append(cmd[cmd.index("--model")+1])
                elif cmd[0] == w / "hawk-arena":
                    paths = cmd[cmd.index("--players")+1].split(",")
                    self.assertEqual(paths[1:], [str(main)] * 2)
                    hu = "--heads-up" in cmd
                    rotations = 2 if hu else 3
                    groups = [int(hu and paths[0].endswith("model.pt"))] * (98304 // rotations)
                    row = dict(seed=cmd[cmd.index("--seed")+1], rotations=rotations, paired=True,
                               tournaments=98304, heads_up=hu, equal_hu=False, stack_pool=None,
                               hu_bank="", players=[dict(path=p, profit_chips=0) for p in paths],
                               group_wins=groups, wins=sum(groups), win_rate=sum(groups)/98304)
                    cmd[cmd.index("--json")+1].write_text(json.dumps(row))

            with patch.dict(os.environ, HAWK_POOL_SOCKET="test"), \
                    patch("neural_agent.vr.hawk_v28.subprocess.run", side_effect=simulate):
                train(w, "BR2", response=True)
            parent = w.parent / "generation-2/BR2.pt"
            self.assertEqual(sources, [parent, parent, w / "br-3/round-1/train/model.pt",
                                       w / "br-3/round-2/train/model.pt"])
            self.assertFalse(json.loads((w / "br-3/gate.json").read_text())["promote"])
            self.assertFalse((w / "BR3.pt").exists())
            self.assertEqual(main.read_bytes(), b"fixed")
