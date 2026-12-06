import io
import random
import unittest

from .buffers import step_seed
from .dataset import Strategy
from .pi_replay import delta, load_recent, write_part


class PartitionedPiTest(unittest.TestCase):
    def test_delta_and_compaction_are_the_same_reservoir(self):
        expected = []
        parts = []
        seen = 0
        for iteration in range(2, 9):
            batch = [Strategy(bytes([iteration, i]), (1., 0., 0., 0., 0., 0.), iteration)
                     for i in range(iteration)]
            rng = random.Random(step_seed(43, "pi-slot-reservoir", iteration))
            for n, row in enumerate(batch, seen + 1):
                if n <= 5:
                    expected.append(row)
                elif (slot := rng.randrange(n)) < 5:
                    expected[slot] = row
            new_seen, changes = delta(((x, None) for x in batch), iteration, 43, 5, seen)
            part = io.BytesIO()
            write_part(part, changes, sorted(changes), iteration, 5, seen, new_seen, False)
            parts.append(part)
            seen = new_seen
            recent = load_recent(parts, 5, seen, iteration)
            self.assertEqual(list(recent.observations), [x.observation for x in expected])
            self.assertEqual(list(recent.ages), [x.iteration for x in expected])
            if iteration == 5:
                base = io.BytesIO()
                write_part(base, recent, range(len(recent)), iteration, 5, 0, seen, True)
                parts = [base]
        with self.assertRaises(ValueError):
            load_recent(parts[:-1], 5, seen, 8)
