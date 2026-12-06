"""Bounded incremental replay, independent of the retained raw shards."""

from dataclasses import dataclass, field
import hashlib

import pyarrow as pa
import pyarrow.parquet as pq

from ..cancellation import ensure_active
from .dataset import Transition


def step_seed(seed, domain, step):
    key = f"pokerlab-vr-rng-v1:{seed}:{domain}:{step}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little")


@dataclass
class Ring:
    """Keep the most recent transitions in fixed physical slot order."""

    capacity: int
    seen: int = 0
    rows: list = field(default_factory=list)

    def add(self, row):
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
    q: Ring
    pi_capacity: int  # Retained in the v1 Parquet metadata; Π slots live in separate parts.

    @classmethod
    def empty(cls, q_capacity, pi_capacity):
        if min(q_capacity, pi_capacity) < 1:
            raise ValueError("invalid replay capacity")
        return cls(0, Ring(q_capacity), pi_capacity)

    def update(self, iteration, rows, cancel=None):
        if iteration != self.iteration + 1:
            raise ValueError("VR replay must advance exactly one iteration")
        for i, (_, transition) in enumerate(rows):
            if i % 512 == 0:
                ensure_active(cancel)
            self.q.add(transition)
        ensure_active(cancel)
        self.iteration = iteration


_FORMAT = b"pokerlab-vr-buffers-v1"
_SCHEMA = pa.schema([
    ("kind", pa.int8()), ("observation", pa.binary()), ("target", pa.list_(pa.float64())),
    ("iteration", pa.int32()), ("actor", pa.int8()), ("action", pa.int8()),
    ("reward", pa.float64()), ("next_q", pa.binary()), ("next_observation", pa.binary()),
    ("next_actor", pa.int8()),
])
_LEAGUE_SCHEMA = _SCHEMA.append(pa.field("lineup", pa.int16()))


def save_buffers(path, buffers, cancel=None, *, league=False):
    metadata = {b"pokerlab_schema": _FORMAT, b"iteration": str(buffers.iteration).encode(),
                b"q_mode": b"fifo-v1", b"q": f"{buffers.q.capacity},{buffers.q.seen}".encode(),
                b"pi": f"{buffers.pi_capacity},0".encode()}
    if league:
        metadata[b"pokerlab_schema"] = b"pokerlab-vr-league-buffers-v1"
    schema = (_LEAGUE_SCHEMA if league else _SCHEMA).with_metadata(metadata)
    with pq.ParquetWriter(path, schema, compression="zstd") as out:
        for start in range(0, len(buffers.q.rows), 2048):
            ensure_active(cancel)
            chunk = buffers.q.rows[start:start + 2048]
            records = [dict(kind=0, observation=x.q, actor=x.actor, action=x.action, reward=x.reward,
                            next_q=x.next_q, next_observation=x.next_observation, next_actor=x.next_actor)
                       for x in chunk]
            if league:
                for record, x in zip(records, chunk):
                    record["lineup"] = x.lineup
            out.write_table(pa.Table.from_pylist(records, schema=schema))
    ensure_active(cancel)


def load_buffers(path, iteration, capacities, cancel=None, *, league=False):
    file = pq.ParquetFile(path)
    schema = file.schema_arrow
    meta = schema.metadata or {}
    expected = b"pokerlab-vr-league-buffers-v1" if league else _FORMAT
    if (not schema.equals(_LEAGUE_SCHEMA if league else _SCHEMA, check_metadata=False) or meta.get(b"pokerlab_schema") != expected
            or meta.get(b"iteration") != str(iteration).encode() or meta.get(b"q_mode") != b"fifo-v1"
            or b"advantage" in meta or meta.get(b"pi") != f"{capacities[1]},0".encode()):
        raise ValueError("incompatible VR replay snapshot")
    out = Buffers.empty(*capacities)
    out.iteration = iteration
    cap, seen = map(int, meta[b"q"].split(b","))
    if out.q.capacity != cap or seen < 0:
        raise ValueError("incorrect VR replay capacity or count")
    out.q.seen = seen
    for batch in file.iter_batches(batch_size=2048):
        ensure_active(cancel)
        for r in batch.to_pylist():
            if r["kind"] != 0 or not r["observation"]:
                raise ValueError("invalid VR replay row")
            lineup = r["lineup"] if league else 0
            if league and (lineup is None or not 1 <= (lineup & 7) <= 3):
                raise ValueError("invalid league critic replay lineup")
            out.q.rows.append(Transition(r["observation"], r["actor"], r["action"], r["reward"],
                                         r["next_q"], r["next_observation"], r["next_actor"], lineup))
    if len(out.q.rows) != min(cap, seen):
        raise ValueError("VR replay row count differs from metadata")
    return out
