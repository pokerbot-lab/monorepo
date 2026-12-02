import io
import json
import tarfile
import unittest

import torch

from .buffers import Buffers, Reservoir, StrategyBatches, save_buffers, step_seed
from .dataset import Strategy
from .fit import Fit, Head, Spec
from .pi_replay import delta, load_bundle, load_recent, write_part
from .test_vr import sample_observation


class PartitionedPiTest(unittest.TestCase):
    def test_delta_and_compaction_are_the_same_reservoir(self):
        import random
        old = Reservoir(5)
        parts = []
        seen = 0
        for iteration in range(2, 9):
            batch = [Strategy(bytes([iteration, i]), (1., 0., 0., 0., 0., 0.), iteration)
                     for i in range(iteration)]
            rng = random.Random(step_seed(43, "pi-slot-reservoir", iteration))
            for row in batch:
                # Filling doesn't consume RNG in either reservoir.
                old.add(row, rng)
            new_seen, changes = delta(((x, None) for x in batch), iteration, 43, 5, seen)
            part = io.BytesIO()
            write_part(part, changes, sorted(changes), iteration, 5, seen, new_seen, False)
            parts.append(part)
            seen = new_seen
            recent = load_recent(parts, 5, seen, iteration)
            self.assertEqual(list(recent.observations), [x.observation for x in old.rows])
            self.assertEqual(list(recent.ages), [x.iteration for x in old.rows])
            if iteration == 5:
                base = io.BytesIO()
                write_part(base, recent, range(len(recent)), iteration, 5, 0, seen, True)
                parts = [base]
        with self.assertRaises(ValueError):
            load_recent(parts[:-1], 5, seen, 8)

    def test_bundle_weights_unique_observations_and_exact_resume(self):
        import random
        cap = 7
        history = Buffers.empty(1, 2)
        history.iteration, history.pi.seen = 3, 5

        def row(index, iteration):
            obs = sample_observation()
            obs.globals[0] = index
            label = (0., .6, .4, 0., 0., 0.) if index % 2 else (0., .2, .8, 0., 0., 0.)
            return Strategy(obs.SerializeToString(), label, iteration)

        history.pi.rows = [row(0, 3), row(1, 1)]
        legacy = io.BytesIO()
        save_buffers(legacy, history)
        fresh = io.BytesIO()
        write_part(fresh, [row(1, 4), row(2, 4), row(3, 4)], range(3), 4, 5, 0, 3, False)
        bundle = io.BytesIO()
        meta = dict(format="pokerlab-vr-pi-bundle-v1", iteration=4, capacity=cap, history_iteration=3,
                    history_q_capacity=1, history_pi_capacity=2, history_seen=5, recent_seen=3)
        with tarfile.open(fileobj=bundle, mode="w") as archive:
            for name, body in (("manifest.json", json.dumps(meta).encode()), ("history.parquet", legacy.getvalue()),
                               ("recent-0000.parquet", fresh.getvalue())):
                item = tarfile.TarInfo(name)
                item.size = len(body)
                archive.addfile(item, io.BytesIO(body))
        # Test via an opened tar stream, exactly as with a verified signed link.
        bundle.seek(0)
        decoded = load_bundle(bundle, 4, cap)
        self.assertEqual((len(decoded), decoded.seen), (5, 8))
        self.assertAlmostEqual(decoded.correction(0), (5 / 2) / (8 / 5))
        self.assertAlmostEqual(decoded.correction(4), (3 / 3) / (8 / 5))
        picker = StrategyBatches(decoded, decoded.observations(), decoded.correction)
        batch, weights = picker.batch(random.Random(11), 4)
        self.assertEqual(len(set(x.observation for x in batch)), 4)
        self.assertTrue(all(w > 0 for w in weights))
        spec = Spec("Pi", 4, "a" * 64, Head(32, 1, 64, 1, 100000), 17, 3, 4, .001,
                    microbatch=2, cold_start=True, reference_fit=True)
        fit = Fit(spec, torch.device("cpu"), decoded, {})
        fit.advance()
        checkpoint = io.BytesIO()
        fit.checkpoint(checkpoint)
        checkpoint.seek(0)
        resumed = Fit(spec, torch.device("cpu"), decoded, {})
        resumed.restore(checkpoint, 1)
        for _ in range(2):
            self.assertEqual(fit.advance(), resumed.advance())
        for a, b in zip(fit.model.parameters(), resumed.model.parameters()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
