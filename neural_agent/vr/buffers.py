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


@dataclass(frozen=True, slots=True)
class Advantage:
    observation: bytes
    target: tuple
    iteration: int


@dataclass
class Buffers:
    iteration: int
    q: Reservoir
    pi: Reservoir
    advantage: Ring | None = None

    @classmethod
    def empty(cls, q_capacity, pi_capacity, *, fifo_q=False, advantage_capacity=0):
        if min(q_capacity, pi_capacity) < 1 or advantage_capacity < 0:
            raise ValueError("invalid replay capacity")
        return cls(0, (Ring if fifo_q else Reservoir)(q_capacity), Reservoir(pi_capacity),
                   Ring(advantage_capacity) if advantage_capacity else None)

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
            if self.advantage is not None and isinstance(target, tuple):
                self.advantage.add(Advantage(*target, iteration), None)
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
_LEAGUE_SCHEMA = _SCHEMA.append(pa.field("lineup", pa.int16()))


def save_buffers(path, buffers, cancel=None, *, league=False):
    metadata = {b"pokerlab_schema": _FORMAT, b"iteration": str(buffers.iteration).encode()}
    if isinstance(buffers.q, Ring):
        metadata[b"q_mode"] = b"fifo-v1"
    names = ("q", "pi") if buffers.advantage is None else ("q", "pi", "advantage")
    for name in names:
        r = getattr(buffers, name)
        metadata[name.encode()] = f"{r.capacity},{r.seen}".encode()
    if league:
        metadata[b"pokerlab_schema"] = b"pokerlab-vr-league-buffers-v1"
    schema = (_LEAGUE_SCHEMA if league else _SCHEMA).with_metadata(metadata)
    with pq.ParquetWriter(path, schema, compression="zstd") as out:
        for kind, name in enumerate(names):
            r = getattr(buffers, name)
            for start in range(0, len(r.rows), 2048):
                ensure_active(cancel)
                chunk = r.rows[start:start + 2048]
                if kind == 0:
                    records = [dict(kind=0, observation=x.q, actor=x.actor, action=x.action, reward=x.reward,
                                     next_q=x.next_q, next_observation=x.next_observation, next_actor=x.next_actor)
                                for x in chunk]
                    if league:
                        for record, x in zip(records, chunk):
                            record["lineup"] = x.lineup
                else:
                    records = [dict(kind=kind, observation=x.observation, target=x.target, iteration=x.iteration)
                               for x in chunk]
                out.write_table(pa.Table.from_pylist(records, schema=schema))
    ensure_active(cancel)


def load_buffers(path, iteration, capacities, roles=("q", "pi"), cancel=None, *, advantage_capacity=0, league=False):
    file = pq.ParquetFile(path)
    schema = file.schema_arrow
    meta = schema.metadata or {}
    expected = b"pokerlab-vr-league-buffers-v1" if league else _FORMAT
    if (not schema.equals(_LEAGUE_SCHEMA if league else _SCHEMA, check_metadata=False) or meta.get(b"pokerlab_schema") != expected
            or meta.get(b"iteration") != str(iteration).encode()):
        raise ValueError("incompatible VR replay snapshot")
    mode = meta.get(b"q_mode", b"reservoir-v1")
    if mode not in (b"reservoir-v1", b"fifo-v1"):
        raise ValueError("unknown VR Q buffer mode")
    if bool(advantage_capacity) != (b"advantage" in meta):
        raise ValueError("missing or unexpected VR advantage replay")
    out = Buffers.empty(*capacities, fifo_q=mode == b"fifo-v1", advantage_capacity=advantage_capacity)
    out.iteration = iteration
    names = ("q", "pi", "advantage") if advantage_capacity else ("q", "pi")
    for name in names:
        cap, seen = map(int, meta[name.encode()].split(b","))
        store = getattr(out, name)
        if store.capacity != cap or seen < 0:
            raise ValueError("incorrect VR replay capacity or count")
        store.seen = seen
    counts = [0] * len(names)
    last_kind = 0
    for batch in file.iter_batches(batch_size=2048):
        ensure_active(cancel)
        for r in batch.to_pylist():
            kind = r["kind"]
            if (not last_kind <= kind < len(names)
                    or not r["observation"]):
                raise ValueError("invalid VR replay row")
            last_kind = kind
            counts[kind] += 1
            if kind == 0 and "q" in roles:
                lineup = r["lineup"] if league else 0
                if league and (lineup is None or not 1 <= (lineup & 7) <= 3):
                    raise ValueError("invalid league critic replay lineup")
                out.q.rows.append(Transition(r["observation"], r["actor"], r["action"], r["reward"],
                                              r["next_q"], r["next_observation"], r["next_actor"], lineup))
            elif kind == 1 and "pi" in roles:
                if not 1 <= r["iteration"] <= iteration:
                    raise ValueError("invalid strategy replay age")
                out.pi.rows.append(Strategy(r["observation"], tuple(r["target"]), r["iteration"]))
            elif kind == 2 and "advantage" in roles:
                if not 1 <= r["iteration"] <= iteration or len(r["target"]) != 6:
                    raise ValueError("invalid advantage replay label or age")
                out.advantage.rows.append(Advantage(r["observation"], tuple(r["target"]), r["iteration"]))
    if counts != [min(getattr(out, n).capacity, getattr(out, n).seen) for n in names]:
        raise ValueError("VR replay row count differs from metadata")
    return out
