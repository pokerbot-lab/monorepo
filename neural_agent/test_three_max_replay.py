import random
import unittest

from .proto import lab_pb2 as pb
from .three_max_replay import ThreeMaxReplay, replay_stratum


def observation(i, hand=2, street=0, players=2, statuses=(3, 3, 3), paid=(20, 20, 20)):
    g = [0] * 32
    g[:3] = [street, players, hand]
    g[6], g[7], g[15] = 10, 20, 1500
    for j, (status, chips) in enumerate(zip(statuses, paid)):
        g[17 + j * 4], g[19 + j * 4] = chips, status
    g[5] = i
    return pb.Observation(globals=g, cards=[1, 13, 0, 0, 0, 0, 0], legal=3, exact_blind_clock=True)


class TestThreeMaxReplay(unittest.TestCase):
    def test_bands_and_early_pots(self):
        for hand, band in [(7, 1), (10, 1), (11, 2), (15, 2), (16, 3), (47, 3)]:
            for street in range(4):
                self.assertEqual(replay_stratum(observation(0, hand, street, 3)), 4 * band + street)
                self.assertEqual(replay_stratum(observation(0, hand, street, 2)), -1)
        self.assertEqual(replay_stratum(observation(0, 4, 3, 3, (3, 2, 3))), 3)
        self.assertEqual(replay_stratum(observation(0, 4, 3, 3, (3, 2, 1))), -1)
        self.assertEqual(replay_stratum(observation(0, 4, 0, 3, (3, 2, 3), (30, 20, 30))), 0)
        self.assertEqual(replay_stratum(observation(0, 4, 0, 3, (3, 2, 3), (30, 20, 20))), -1)

    def test_no_duplicate_observations_and_small_bonus(self):
        base = [observation(i, 2, 0, 2).SerializeToString() for i in range(192)]
        target = [observation(i, 12, i % 4, 3).SerializeToString() for i in range(48)]
        rows = [(raw, [float(j)], 1) for j, raw in enumerate(base + target)]
        # Same observation can carry different stochastic targets, even
        # across generations. No two labels for it may share a minibatch.
        rows.extend((raw, [-1.0], 2) for raw in base[:64] + target[:1])
        replay = ThreeMaxReplay(rows)
        rng = random.Random(4)
        for _ in range(48):
            previous = replay.bonus[:]
            batch = replay.sample(rng, 128)
            self.assertEqual(len(batch), 128)
            self.assertEqual(len({row[0] for row in batch}), 128)
            self.assertLessEqual(sum(replay.bonus) - sum(previous), 8)
            self.assertTrue(all(0 <= p - q <= 2 for p, q in zip(replay.bonus, previous)))
        self.assertGreater(sum(replay.bonus), 0)
        self.assertEqual(sum(replay.pool), 49)
        self.assertEqual(len(replay.index), 240)

    def test_extreme_duplicates_shrink_instead_of_repeating_and_retain_both_generations(self):
        a = observation(1, 18, 3, 3).SerializeToString()
        b = observation(2).SerializeToString()
        replay = ThreeMaxReplay([(a, [0.0], 1), (a, [1.0], 2)] * 100 + [(b, [2.0], 1)])
        rng = random.Random(29)
        iterations = set()
        for _ in range(20):
            batch = replay.sample(rng, 128)
            self.assertEqual(len(batch), 2)
            self.assertEqual({row[0] for row in batch}, {a, b})
            iterations.update(row[2] for row in batch if row[0] == a)
        self.assertEqual(iterations, {1, 2})
        self.assertEqual(sum(replay.bonus), 0)

    def test_effective_batch_is_disjoint_and_counts_only_accepted_draws(self):
        rows = [(observation(i, 12, i % 4, 3).SerializeToString(), [0.], 1) for i in range(256)]
        rows += [(raw, [1.], 2) for raw, _, _ in rows[:32]]
        replay = ThreeMaxReplay(rows)
        first, second = replay.microbatch_pair(random.Random(13), 128)
        self.assertEqual((len(first), len(second)), (128, 128))
        self.assertEqual(len({row[0] for row in first + second}), 256)
        self.assertEqual(sum(replay.draws), 256)
        self.assertEqual(replay.sampled_by_format_street, [0, 0, 0, 0, 64, 64, 64, 64])
        with self.assertRaisesRegex(ValueError, "two full"):
            ThreeMaxReplay(rows[:200]).microbatch_pair(random.Random(13), 128)
