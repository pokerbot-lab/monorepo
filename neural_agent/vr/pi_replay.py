"""Append-only slot deltas for the post-migration Π reservoir."""

import random

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from ..cancellation import ensure_active
from .buffers import step_seed
from .dataset import Strategy
from .hand_features import HandFeatures, FEATURES
from ..proto.lab_pb2 import Observation


_FORMAT = b"pokerlab-vr-pi-slots-v1"
_SCHEMA = pa.schema([("slot", pa.int32()), ("observation", pa.binary()),
                     ("target", pa.list_(pa.float64(), 6)), ("iteration", pa.int32())])
_LEAGUE_SCHEMA = _SCHEMA.append(pa.field("teacher", pa.int8()))
_FEATURE_SCHEMA = _LEAGUE_SCHEMA.append(pa.field("hand_features_v1", pa.binary(FEATURES)))
_V2 = b"pokerlab-vr-league-pi-slots-v2"


class RecentRows:
    """Keep the live index in memory, not millions of boxed target floats."""

    def __init__(self, size, features=False):
        self.observations = [None] * size
        self.targets = np.empty((size, 6), dtype=np.float64)
        self.ages = np.zeros(size, dtype=np.int32)
        self.teacher = np.zeros(size, dtype=np.int8)
        self.features = np.zeros((size, FEATURES), dtype=np.uint8) if features else None

    def put(self, slot, row):
        self.observations[slot], self.targets[slot], self.ages[slot] = (
            row.observation, row.target, row.iteration)
        self.teacher[slot] = row.teacher
        if self.features is not None and row.hand_features:
            self.features[slot] = np.frombuffer(row.hand_features, dtype=np.uint8)
        elif self.features is not None:
            self.features[slot] = 0  # Recompute fresh slots in write_part.

    def __len__(self):
        return len(self.observations)

    def __getitem__(self, slot):
        features = b"" if self.features is None else self.features[slot].tobytes()
        return Strategy(self.observations[slot], self.targets[slot].tolist(), int(self.ages[slot]), int(self.teacher[slot]), features)


def delta(rows, iteration, seed, capacity, prior, cancel=None):
    if iteration < 1 or capacity < 1 or prior < 0:
        raise ValueError("invalid VR Π delta descriptor")
    rng = random.Random(step_seed(seed, "pi-slot-reservoir", iteration))
    changed = {}
    seen = prior
    for i, (row, _) in enumerate(rows):
        if i % 512 == 0:
            ensure_active(cancel)
        if isinstance(row, Strategy):
            seen += 1
            slot = seen - 1 if seen <= capacity else rng.randrange(seen)
            if slot < capacity:
                changed[slot] = row
    return seen, changed


def write_part(path, rows, slots, iteration, capacity, prior, seen, base, cancel=None, *, league=False, epoch=0):
    meta = {b"format": _FORMAT, b"iteration": str(iteration).encode(),
            b"capacity": str(capacity).encode(), b"prior": str(prior).encode(),
            b"seen": str(seen).encode(), b"base": str(int(base)).encode()}
    if league:
        meta[b"format"] = b"pokerlab-vr-league-pi-slots-v1"
    if epoch and (not league or not 1 <= epoch <= iteration):
        raise ValueError("invalid feature reservoir epoch")
    if epoch:
        meta[b"format"], meta[b"feature_epoch"] = _V2, str(epoch).encode()
        encoder = HandFeatures()
    schema = (_FEATURE_SCHEMA if epoch else _LEAGUE_SCHEMA if league else _SCHEMA).with_metadata(meta)
    with pq.ParquetWriter(path, schema, compression="zstd") as out:
        for start in range(0, len(slots), 4096):
            ensure_active(cancel)
            entries = []
            for slot in slots[start:start + 4096]:
                row = rows[slot]
                entries.append(dict(slot=slot, observation=row.observation,
                                    target=row.target, iteration=row.iteration))
                if league:
                    entries[-1]["teacher"] = row.teacher
            if epoch:
                cards = torch.tensor([list(Observation.FromString(x["observation"]).cards) for x in entries])
                for x, f in zip(entries, encoder(cards).numpy()):
                    x["hand_features_v1"] = f.tobytes()
            out.write_table(pa.Table.from_pylist(entries, schema=schema))


def load_recent(parts, capacity, seen, iteration, cancel=None, *, size=None, epoch=0):
    n = min(capacity, seen)
    result = RecentRows(n if size is None else size, features=bool(epoch))
    last_seen, last_iteration = 0, None
    previous_format = None
    for f in parts:
        file = pq.ParquetFile(f)
        meta = file.schema_arrow.metadata or {}
        fmt = meta.get(b"format")
        league = fmt in (_V2, b"pokerlab-vr-league-pi-slots-v1")
        if (fmt not in (_FORMAT, b"pokerlab-vr-league-pi-slots-v1", _V2)
                or (fmt == _V2) != bool(epoch) or int(meta.get(b"feature_epoch", b"0")) != epoch
                or not file.schema_arrow.equals(_FEATURE_SCHEMA if epoch else _LEAGUE_SCHEMA if league else _SCHEMA, check_metadata=False)
                or previous_format is not None and fmt != previous_format):
            raise ValueError("invalid VR Π replay chunk")
        previous_format = fmt
        t, cap, prior, total, base = (int(meta[key]) for key in
                                      (b"iteration", b"capacity", b"prior", b"seen", b"base"))
        if (cap != capacity or not max(1, epoch) <= t <= iteration or not last_seen <= total <= seen
                or epoch and last_iteration is None and not base and t != epoch
                or base not in (0, 1) or base and last_iteration is not None
                or prior != last_seen or last_iteration is not None and t != last_iteration + 1):
            raise ValueError("inconsistent VR Π replay chunk header")
        prev, added = -1, 0
        first_new, current_size = min(cap, prior), min(cap, total)
        for batch in file.iter_batches(batch_size=4096):
            ensure_active(cancel)
            for x in batch.to_pylist():
                slot, age = x["slot"], x["iteration"]
                if (not prev < slot < current_size or not max(1, epoch) <= age <= t or not base and age != t
                        or not x["observation"] or x["target"] is None):
                    raise ValueError("invalid VR Π slot update")
                if slot >= first_new:
                    added += 1
                teacher = x["teacher"] if league else 0
                if league and not 1 <= teacher <= 5:
                    raise ValueError("missing league strategy teacher")
                result.put(slot, Strategy(x["observation"], x["target"], age, teacher, x.get("hand_features_v1", b"")))
                prev = slot
        if added != current_size - first_new:
            raise ValueError("missing VR Π replay slots")
        last_seen, last_iteration = total, t
    if last_seen != seen or last_iteration is not None and last_iteration != iteration:
        raise ValueError("incomplete VR Π replay chain")
    return result
