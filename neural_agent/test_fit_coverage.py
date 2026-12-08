import random
import unittest
from threading import Event

from .cancellation import JobCancelled
from .fit_coverage import FitCoverageReplay, classify
from .test_three_max_replay import observation


def row(i, fmt=2, street=0, board=(16, 31, 46, 8, 10), call=0):
    o = observation(i, 12, street, fmt, (3, 3, 0 if fmt == 2 else 3))
    n = (0, 3, 4, 5)[street]
    o.cards[2:2+n] = board[:n]
    o.globals[8], o.globals[9], o.globals[12] = 100, call, 1
    o.globals[16], o.globals[20], o.globals[24] = 300, 300, 300 if fmt == 3 else 0
    return o


def record(o, age=1):
    return o.SerializeToString(), [float(age)] * 6, age


class TestFitCoverageReplay(unittest.TestCase):
    def test_classifies_public_context_including_current_street_commitments(self):
        o = row(0, 3, 1, board=(3, 16, 5), call=60)
        o.globals[20], o.globals[22], o.globals[21], o.globals[23] = 0, 300, 300, 2
        o.globals[24], o.globals[27] = 0, 1
        axes, key = classify(o)
        self.assertEqual(axes, (5, 6, 3, 3, 2, 12, 9))
        other = row(2, 3, 1, board=(3, 16, 5), call=0)
        self.assertEqual(classify(other)[1], key)
        self.assertNotEqual(classify(row(2, 3, 1))[1], key)
        first = row(0)
        self.assertLess(classify(first)[1], 0)
        first.globals[12] = 0
        self.assertNotEqual(classify(row(0))[1], classify(first)[1])

    def test_fit_is_deterministic_disjoint_and_covers_rare_primary_groups(self):
        rows = [record(row(i), i % 2 + 1) for i in range(1900)]
        rows += [record(row(i, 3, 1), i % 2 + 1) for i in range(100)]
        rows += [(raw, [-1.] * 6, 2) for raw, _, _ in rows[:40]]
        first = FitCoverageReplay(rows, random.Random(17), 4, 64)
        second = FitCoverageReplay(rows, random.Random(17), 4, 64)
        self.assertEqual(first.batches, second.batches)
        self.assertEqual(first.receipt, second.receipt)
        self.assertNotEqual(first.receipt.selection_sha256,
                            FitCoverageReplay(rows, random.Random(23), 4, 64).receipt.selection_sha256)
        selected = [r[0] for pair in first.batches for micro in pair for r in micro]
        self.assertEqual(len(selected), len(set(selected)))
        self.assertEqual(len(selected), 512)
        self.assertTrue(all(len(micro) == 64 for pair in first.batches for micro in pair))
        for axis in first.receipt.axes:
            self.assertEqual(sum(axis.available), 2000)
            self.assertEqual(sum(axis.sampled), 512)
        mix = first.receipt.axes[0]
        self.assertGreater(mix.sampled[5], 32)
        self.assertEqual(first.receipt.postflop_card_pool, 1)
        self.assertEqual(first.receipt.postflop_card_sampled, 1)
        self.assertLessEqual(first.receipt.priority_rows, 128)

    def test_shortage_and_cancellation_do_not_emit_a_partial_fit(self):
        rows = [record(row(i)) for i in range(10)]
        with self.assertRaisesRegex(ValueError, "10"):
            FitCoverageReplay(rows * 10, random.Random(33), 2, 8)
        cancel = Event()
        cancel.set()
        with self.assertRaises(JobCancelled):
            FitCoverageReplay(rows, random.Random(33), 2, 8, cancel)
