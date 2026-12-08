"""Bounded Hawk advantage replay across iterations.

Rows are written by cmd/hawk-collect as Parquet shards with
(observation, target, iteration). Older JSONL rows are accepted so existing
corpora remain usable.
"""
import base64
import json
import random
from pathlib import Path

import pyarrow.parquet as pq


def _files(path):
    path = Path(path)
    if path.is_dir():
        out = []
        for pattern in ("*.parquet", "*.jsonl"):
            out.extend(path.rglob(pattern))
        return sorted(out)
    return [path]


def iter_rows(path):
    for file in _files(path):
        if file.suffix == ".parquet":
            yield from _iter_parquet(file)
        elif file.suffix == ".jsonl":
            yield from _iter_jsonl(file)
        else:
            raise ValueError(f"unsupported Hawk replay file: {file}")


def _iter_jsonl(file):
    with file.open() as f:
        for line in f:
            row = json.loads(line)
            obs = base64.b64decode(row["o"], validate=True)
            target = tuple(float(x) for x in row["a"])
            if len(target) != 6:
                raise ValueError("Hawk JSON row target must have 6 slots")
            yield obs, target, int(row.get("i", 0))


def _iter_parquet(file):
    source = pq.ParquetFile(file)
    for batch in source.iter_batches(batch_size=2048, columns=["observation", "target", "iteration"]):
        observations = batch.column("observation").to_pylist()
        targets = batch.column("target").to_pylist()
        iterations = batch.column("iteration").to_pylist()
        for obs, target, iteration in zip(observations, targets, iterations):
            if obs is None or target is None or len(target) != 6:
                raise ValueError("invalid Hawk Parquet row")
            yield bytes(obs), tuple(float(x) for x in target), int(iteration)


class Reservoir:
    """Streaming reservoir with iteration tags; memory is bounded by capacity."""

    def __init__(self, capacity, seed):
        if capacity < 1:
            raise ValueError("reservoir capacity must be positive")
        self.capacity = capacity
        self.rng = random.Random(seed)
        self.rows = []
        self.seen = 0
        self.max_iteration = 0

    def add(self, obs, target, iteration):
        self.seen += 1
        self.max_iteration = max(self.max_iteration, iteration)
        row = (obs, tuple(target), int(iteration))
        if len(self.rows) < self.capacity:
            self.rows.append(row)
            return
        slot = self.rng.randrange(self.seen)
        if slot < self.capacity:
            self.rows[slot] = row


def load_reservoir(path, capacity, seed):
    out = Reservoir(capacity, seed)
    for obs, target, iteration in iter_rows(path):
        out.add(obs, target, iteration)
    if not out.rows:
        raise ValueError(f"no Hawk rows in {path}")
    return out


def load_all(path):
    rows = list(iter_rows(path))
    if not rows:
        raise ValueError(f"no Hawk rows in {path}")
    return rows
