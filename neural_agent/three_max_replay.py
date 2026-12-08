from .cancellation import ensure_active
from .proto import lab_pb2 as pb


STRATA = 16


def replay_stratum(observation):
    g = observation.globals
    if len(g) < 28 or g[1] != 3 or not (0 <= g[0] <= 3 and g[2] >= 1):
        return -1
    street, _, hand = g[:3]
    if hand <= 6:
        statuses = g[19:28:4]
        paid = g[17:26:4]
        contested_side = any(status == 2 and cap > 0 and
                             sum(other >= 2 and chips > cap for other, chips in zip(statuses, paid)) >= 2
                             for status, cap in zip(statuses, paid))
        if not (street > 0 and all(status >= 2 for status in statuses) or contested_side):
            return -1
        band = 0
    else:
        band = 1 if hand <= 10 else 2 if hand <= 15 else 3
    return 4 * band + street


class ThreeMaxReplay:
    """Preserve the reservoir; never draw the same serialized observation twice in a minibatch."""

    def __init__(self, rows, cancel=None):
        self.rows = rows
        self.index = {}  # Raw observation -> (stratum, first index; fallback only).
        self.pool = [0] * STRATA
        self.draws = [0] * STRATA
        self.bonus = [0] * STRATA
        self.sampled_by_format_street = [0] * 8
        for i, (raw, _, _) in enumerate(rows):
            if i % 2048 == 0:
                ensure_active(cancel)
            key = self.index.get(raw)
            if key is None:
                key = (replay_stratum(pb.Observation.FromString(raw)), i)
                self.index[raw] = key
            if key[0] >= 0:
                self.pool[key[0]] += 1
        self.has_targets = any(self.pool)

    def sample(self, rng, size, exclude=()):
        size = min(size, len(self.index) - len(exclude))
        universe = range(len(self.rows))
        selected = set(exclude)
        baseline = []

        def add(i):
            raw = self.rows[i][0]
            if raw not in selected:
                selected.add(raw)
                baseline.append(i)

        for i in rng.sample(universe, size):
            add(i)
        # Normally there are few or no collisions. Bound work for a reservoir
        # containing many duplicate keys, then fill from unused unique keys.
        if len(baseline) < size:
            for i in rng.sample(universe, min(2 * size, len(universe))):
                add(i)
                if len(baseline) == size:
                    break
        if len(baseline) < size:
            remain = [i for raw, (_, i) in self.index.items() if raw not in selected]
            for i in rng.sample(remain, size - len(baseline)):
                add(i)

        replaceable = [j for j, i in enumerate(baseline) if self.index[self.rows[i][0]][0] < 0]
        limit = min(size // 16, len(replaceable))
        if self.has_targets and limit:
            # A second *uniform row* lottery gives small buckets no fixed
            # floor and at most one extra chance, never a forced rare repeat.
            added = []
            groups = [0] * STRATA
            for i in rng.sample(universe, size):
                raw = self.rows[i][0]
                kind = self.index[raw][0]
                if kind >= 0 and raw not in selected and groups[kind] < 2:
                    selected.add(raw)
                    groups[kind] += 1
                    self.bonus[kind] += 1
                    added.append(i)
                    if len(added) == limit:
                        break
            for j, i in zip(rng.sample(replaceable, len(added)), added):
                baseline[j] = i

        for i in baseline:
            kind = self.index[self.rows[i][0]][0]
            if kind >= 0:
                self.draws[kind] += 1
        return [self.rows[i] for i in baseline]

    def microbatch_pair(self, rng, size):
        if len(self.index) < 2 * size:
            raise ValueError("advantage accumulation needs two full, disjoint microbatches")
        first = self.sample(rng, size)
        taken = {row[0] for row in first}
        draws, bonus = self.draws.copy(), self.bonus.copy()
        for _ in range(100):
            second = self.sample(rng, size)
            if not any(row[0] in taken for row in second):
                break
            # Rejected samples advance RNG, but are not optimizer draws.
            self.draws[:], self.bonus[:] = draws, bonus
        else:
            # When a tiny pool occupies most of the batch, ordinary redraws
            # need not converge quickly. Refill directly from untaken keys.
            second = self.sample(rng, size, exclude=taken)
        for batch in (first, second):
            for raw, _, _ in batch:
                g = pb.Observation.FromString(raw).globals
                if len(g) < 2 or g[1] not in (2, 3) or not 0 <= g[0] < 4:
                    raise ValueError("invalid format or street in an accumulated minibatch")
                self.sampled_by_format_street[4 * (g[1] - 2) + g[0]] += 1
        return first, second

    def restore(self, counts, step, batch_size, microbatches=1):
        if not isinstance(counts, (tuple, list)) or len(counts) != 2:
            raise ValueError("missing 3-Max replay counters")
        draws, bonus = counts
        micro = min(batch_size, len(self.index))
        size = micro * microbatches
        if (len(draws) != STRATA or len(bonus) != STRATA
                or size > len(self.index)
                or any(not 0 <= b <= min(d, 2 * microbatches * step) or not 0 <= d <= min(size, p) * step
                       for d, b, p in zip(draws, bonus, self.pool))
                or sum(draws) > size * step or sum(bonus) > (micro // 16) * microbatches * step):
            raise ValueError("invalid 3-Max replay counters")
        self.draws, self.bonus = list(draws), list(bonus)

    def receipt(self, sampled_rows):
        return pb.ThreeMaxReplay(unique_observations=len(self.index), pool=self.pool,
                                 draws=self.draws, bonus=self.bonus, sampled_rows=sampled_rows,
                                 sampled_by_format_street=(self.sampled_by_format_street
                                                           if any(self.sampled_by_format_street) else []))
