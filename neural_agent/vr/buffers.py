"""Bounded incremental replay, independent of the retained raw shards."""

from dataclasses import dataclass, field
import hashlib
import random

import pyarrow as pa
import pyarrow.parquet as pq

from ..cancellation import ensure_active
from .dataset import Strategy, Transition


def step_seed(seed, domain, step):
    key = f"pokerlab-vr-rng-v1:{seed}:{domain}:{step}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little")


@dataclass
class Reservoir:
    capacity: int
    seen: int = 0
    rows: list = field(default_factory=list)

    def add(self, row, rng):
        self.seen += 1
        if len(self.rows) < self.capacity:
            self.rows.append(row)
        else:
            slot = rng.randrange(self.seen)
            if slot < self.capacity:
                self.rows[slot] = row


@dataclass
class Ring(Reservoir):
    """Keep the most recent transitions in fixed physical slot order."""

    def add(self, row, rng):
        cursor = self.seen % self.capacity
        if len(self.rows) < self.capacity:
            self.rows.append(row)
        else:
            self.rows[cursor] = row
        self.seen += 1


@dataclass
class Buffers:
    iteration: int
    q: Reservoir
    pi: Reservoir

    @classmethod
    def empty(cls, q_capacity, pi_capacity, *, fifo_q=False):
        if min(q_capacity, pi_capacity) < 1:
            raise ValueError("invalid replay capacity")
        return cls(0, (Ring if fifo_q else Reservoir)(q_capacity), Reservoir(pi_capacity))

    def set_q_mode(self, fifo):
        if fifo and not isinstance(self.q, Ring):
            if self.q.seen != len(self.q.rows):
                raise ValueError("cannot recover FIFO order from a saturated VR Q reservoir")
            self.q = Ring(self.q.capacity, self.q.seen, self.q.rows)
        elif not fifo and isinstance(self.q, Ring):
            raise ValueError("cannot resume a FIFO Q buffer in reservoir mode")

    def update(self, iteration, seed, rows, cancel=None, *, q_only=False):
        if iteration != self.iteration + 1:
            raise ValueError("VR reservoirs must advance exactly one iteration")
        q_rng = random.Random(step_seed(seed, "q-reservoir", iteration))
        pi_rng = random.Random(step_seed(seed, "pi-reservoir", iteration))
        for i, (target, transition) in enumerate(rows):
            if i % 512 == 0:
                ensure_active(cancel)
            self.q.add(transition, q_rng)
            if not q_only and isinstance(target, Strategy):
                self.pi.add(target, pi_rng)
        ensure_active(cancel)
        self.iteration = iteration


class StrategyBatches:
    """Sample distinct groups, correcting for the number of labels in each."""

    def __init__(self, rows, observations=None, correction=None):
        groups = {}
        if observations is None:
            for i, row in enumerate(rows):
                groups.setdefault(row.observation, []).append(i)
        else:
            # Most observations in large replay are singletons. Avoid a
            # separate Python list allocation for each one.
            for i, obs in enumerate(observations):
                group = groups.get(obs)
                if group is None:
                    groups[obs] = i
                elif isinstance(group, int):
                    groups[obs] = [group, i]
                else:
                    group.append(i)
        self.groups = tuple(groups.values())
        self.rows = rows
        self.mean = len(rows) / len(self.groups) if self.groups else 1
        self.correction = correction

    def batch(self, rng, size):
        groups = [self.groups[i] for i in rng.sample(range(len(self.groups)), min(size, len(self.groups)))]
        indices = [g if isinstance(g, int) else rng.choice(g) for g in groups]
        weights = [(1 if isinstance(g, int) else len(g)) / self.mean for g in groups]
        if self.correction is not None:
            weights = [w * self.correction(i) for i, w in zip(indices, weights)]
        return [self.rows[i] for i in indices], weights


_FORMAT = b"pokerlab-vr-buffers-v1"
_SCHEMA = pa.schema([
    ("kind", pa.int8()), ("observation", pa.binary()), ("target", pa.list_(pa.float64())),
    ("iteration", pa.int32()), ("actor", pa.int8()), ("action", pa.int8()),
    ("reward", pa.float64()), ("next_q", pa.binary()), ("next_observation", pa.binary()),
    ("next_actor", pa.int8()),
])


def save_buffers(path, buffers, cancel=None):
    metadata = {b"pokerlab_schema": _FORMAT, b"iteration": str(buffers.iteration).encode()}
    if isinstance(buffers.q, Ring):
        metadata[b"q_mode"] = b"fifo-v1"
    for name in ("q", "pi"):
        r = getattr(buffers, name)
        metadata[name.encode()] = f"{r.capacity},{r.seen}".encode()
    schema = _SCHEMA.with_metadata(metadata)
    with pq.ParquetWriter(path, schema, compression="zstd") as out:
        for kind, r in enumerate((buffers.q, buffers.pi)):
            for start in range(0, len(r.rows), 2048):
                ensure_active(cancel)
                chunk = r.rows[start:start + 2048]
                if kind == 0:
                    records = [dict(kind=0, observation=x.q, actor=x.actor, action=x.action, reward=x.reward,
                                    next_q=x.next_q, next_observation=x.next_observation, next_actor=x.next_actor)
                               for x in chunk]
                else:
                    records = [dict(kind=1, observation=x.observation, target=x.target, iteration=x.iteration)
                               for x in chunk]
                out.write_table(pa.Table.from_pylist(records, schema=schema))
    ensure_active(cancel)


def load_buffers(path, iteration, capacities, roles=("q", "pi"), cancel=None):
    file = pq.ParquetFile(path)
    schema = file.schema_arrow
    meta = schema.metadata or {}
    if (not schema.equals(_SCHEMA, check_metadata=False) or meta.get(b"pokerlab_schema") != _FORMAT
            or meta.get(b"iteration") != str(iteration).encode()):
        raise ValueError("incompatible VR replay snapshot")
    mode = meta.get(b"q_mode", b"reservoir-v1")
    if mode not in (b"reservoir-v1", b"fifo-v1"):
        raise ValueError("unknown VR Q buffer mode")
    out = Buffers.empty(*capacities, fifo_q=mode == b"fifo-v1")
    out.iteration = iteration
    for name in ("q", "pi"):
        cap, seen = map(int, meta[name.encode()].split(b","))
        store = getattr(out, name)
        if store.capacity != cap or seen < 0:
            raise ValueError("incorrect VR replay capacity or count")
        store.seen = seen
    counts = [0, 0]
    for batch in file.iter_batches(batch_size=2048):
        ensure_active(cancel)
        for r in batch.to_pylist():
            kind = r["kind"]
            if (kind not in (0, 1) or kind == 0 and counts[1]
                    or not r["observation"]):
                raise ValueError("invalid VR replay row")
            counts[kind] += 1
            if kind == 0 and "q" in roles:
                out.q.rows.append(Transition(r["observation"], r["actor"], r["action"], r["reward"],
                                             r["next_q"], r["next_observation"], r["next_actor"]))
            elif kind == 1 and "pi" in roles:
                if not 1 <= r["iteration"] <= iteration:
                    raise ValueError("invalid strategy replay age")
                out.pi.rows.append(Strategy(r["observation"], tuple(r["target"]), r["iteration"]))
    if counts != [min(store.capacity, store.seen) for store in (out.q, out.pi)]:
        raise ValueError("VR replay row count differs from metadata")
    return out
