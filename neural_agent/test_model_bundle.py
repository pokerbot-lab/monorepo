import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .artifacts import ArtifactCache, digest
from .model_bundle import LEGACY, export_graph, parity, read_manifest
from .network import EXACT_CLOCK_SCHEMA, STRUCTURED, PokerNetwork, batch_observations, enlarge_advantage
from .proto import lab_pb2 as pb
from .test_fit_coverage import row
from .worker import Worker


class TestPortableAdvantage(unittest.TestCase):
    def test_transfer_scale_invariance_and_classless_inference(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        rules = json.loads(Path("config/spin3x4.json").read_text())
        teacher = PokerNetwork(256, 5).eval()
        teacher.use_training_encoder_path()
        student = enlarge_advantage(teacher, rules).eval()
        student.use_training_encoder_path()
        rows = [row(0), row(1, 3, 1, call=70)]
        rows[1].history.extend([1, 2, 0, 90, 90, 100])
        rows[1].globals[28] = 210
        rows[1].legal = 7
        inputs = [batch_observations([o.SerializeToString() for o in group], "cpu", True)
                  for group in (rows[:1], rows)]
        with torch.inference_mode():
            for x in inputs:
                self.assertLess(parity(teacher(*x), student(*x), x[-1])[0], 2e-5)
        with torch.no_grad():
            # Activate the new route before testing scale invariance.
            student.correction[-1].weight.normal_(std=.01)
        x = inputs[-1]
        c, g, e, p, l = x
        g2, e2 = g.clone(), e.clone()
        g2[:, student.chip_fields] *= 2
        e2[:, :, 3:] *= 2
        with torch.inference_mode():
            torch.testing.assert_close(student(*x), student(c, g2, e2, p, l), atol=1e-6, rtol=1e-5)

        with TemporaryDirectory() as tmp:
            worker = Worker(torch.device("cpu"), 2, None)
            for arch, net, blocks, ffn in ((LEGACY, teacher, 5, 1024), (STRUCTURED, student, 6, 1536)):
                path = Path(tmp) / (arch + ".pt")
                export_graph(path, net, {"head": "advantage", "schema": EXACT_CLOCK_SCHEMA, "architecture": arch,
                                         "width": 256, "blocks": blocks, "ffn": ffn, "rules": rules,
                                         "stable_advantage_inference": True}, inputs)
                self.assertEqual(read_manifest(path)["ffn"], ffn)
                model = pb.Model(id=digest(path), path=str(path), head="advantage", exact_blind_clock=True,
                                 stable_advantage_inference=True, architecture=arch)
                with patch("neural_agent.worker.PokerNetwork", side_effect=AssertionError("eager load")):
                    graph = worker.load(model)
                    extracted = worker.read_checkpoint(model, remote=None, cancel=None)["weights"]
                self.assertEqual(extracted.keys(), net.state_dict().keys())
                with torch.inference_mode():
                    for x in inputs:
                        torch.testing.assert_close(graph(*x), net(*x), atol=2e-5, rtol=1e-5)

    def test_structured_fit_warm_starts_from_portable_weights_and_exports(self):
        torch.set_num_threads(1)
        rules_raw = Path("config/spin3x4.json").read_bytes()
        rules = json.loads(rules_raw)
        student = enlarge_advantage(PokerNetwork(256, 5), rules)
        rows = [row(i, 2 + (i % 2), i % 4).SerializeToString() for i in range(260)]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent_path = root / "parent.pt"
            x = batch_observations(rows[:4], "cpu", True)
            export_graph(parent_path, student, {"head": "advantage", "schema": EXACT_CLOCK_SCHEMA,
                    "architecture": STRUCTURED, "width": 256, "blocks": 6, "ffn": 1536, "rules": rules,
                    "stable_advantage_inference": True}, [x])
            parent = pb.Model(id=digest(parent_path), path=str(parent_path), head="advantage", exact_blind_clock=True,
                              stable_advantage_inference=True, architecture=STRUCTURED)
            path = root / "rows.parquet"
            pq.write_table(pa.table({"observation": rows, "target": [[0.01]*6]*len(rows),
                                     "iteration": [2]*len(rows)}), path)
            worker = Worker(torch.device("cpu"), 1, ArtifactCache(root, 0))
            job = pb.Training(head="advantage", width=256, blocks=6, ffn=1536, architecture=STRUCTURED, output=str(root/"fit.pt"),
                              steps=1, batch_size=128, reservoir_size=260, shards=[str(path)], lineage_parent=parent,
                              rules_json=rules_raw, exact_blind_clock=True, stable_advantage_inference=True,
                              advantage_fit_coverage=True, advantage_microbatches=2)
            trained = worker.train(job, lambda _: None)
            self.assertEqual(trained.lineage_parent_id, parent.id)
            self.assertEqual(trained.fit_coverage.sampled_rows, 256)
            self.assertEqual(trained.model.architecture, STRUCTURED)
            params = worker.read_checkpoint(trained.model, None, None)["weights"]
            self.assertGreater(params["correction.2.weight"].abs().max(), 0)
