"""Versioned Advantage plans for one sealed VR iteration."""

from array import array
from dataclasses import dataclass
import hashlib
import math
import random
import struct
import sys

from ..proto.lab_pb2 import Observation
from ..cancellation import ensure_active
from .buffers import step_seed


def plan_one_pass(eligible, batch, limit, seed, plan, groups=None):
    """Uniform shuffled prefix; for Π choose one random member of each group."""
    used = min(eligible, batch * limit)
    order = array("I", range(eligible))
    if order.itemsize != 4:
        raise RuntimeError("unsupported VR sampler index size")
    rng = random.Random(seed)
    rng.shuffle(order)
    del order[used:]
    sizes = None
    if groups is not None:
        sizes = array("I")
        for i, index in enumerate(order):
            group = groups[index]
            sizes.append(len(group) if isinstance(group, list) else 1)
            order[i] = rng.choice(group) if isinstance(group, list) else group
    receipt = hashlib.sha256(b"pokerlab-vr-one-pass-v1\0" + bytes.fromhex(plan))
    receipt.update(struct.pack("<4Q", eligible, batch, limit, seed))
    for data in (order, sizes):
        if data is not None:
            if sys.byteorder != "little":
                data = data[:]
                data.byteswap()
            receipt.update(data)
    return order, sizes, receipt.hexdigest()


@dataclass(frozen=True)
class AdvantageEpochPlan:
    orders: tuple
    batch_size: int
    steps_per_epoch: int
    sampled: int
    sha256: str
    epoch_sha256: tuple
    prefix_sha256: tuple = ()

    @property
    def steps(self):
        if not self.orders:
            return 0
        last_steps = (len(self.orders[-1]) + self.batch_size - 1) // self.batch_size
        return (len(self.orders) - 1) * self.steps_per_epoch + last_steps

    def indices(self, step):
        if not 0 <= step < self.steps:
            raise IndexError("invalid VR Advantage epoch step")
        epoch, slot = divmod(step, self.steps_per_epoch)
        first = slot * self.batch_size
        return self.orders[epoch][first:first + self.batch_size]


def plan_advantage_epochs(rows, batch, epochs, limit, seed, plan, cancel=None, *, tail_fifths=0):
    """Whole shuffles and an optional final prefix; batches never cross epochs."""
    n = len(rows)
    if batch < 1 or not 1 <= epochs <= 16 or limit < 1 or not 0 <= tail_fifths <= 4:
        raise ValueError("invalid VR Advantage epoch budget")
    steps = (n + batch - 1) // batch
    tail = n * tail_fifths // 5
    total = steps * epochs + (tail + batch - 1) // batch
    if total > limit:
        detail = f"{epochs} complete Advantage epochs" if not tail_fifths else f"{epochs}+{tail_fifths}/5 Advantage epochs"
        raise ValueError(f"{detail} need {total} steps, above limit {limit}")
    base = hashlib.sha256(b"pokerlab-vr-advantage-epoch-v1\0")
    base.update(struct.pack("<3Q", n, batch, seed))
    for i, row in enumerate(rows):
        if i % 512 == 0:
            ensure_active(cancel)
        base.update(struct.pack("<I6d", len(row.observation), *row.target))
        base.update(row.observation)
    domain = b"pokerlab-vr-advantage-epoch-fit-v2\0" if tail_fifths else b"pokerlab-vr-advantage-epoch-fit-v1\0"
    fit = hashlib.sha256(domain + bytes.fromhex(plan))
    fit.update(struct.pack("<Q", epochs))
    if tail_fifths:
        fit.update(struct.pack("<2Q", tail_fifths, tail))
    orders, hashes, prefixes = [], [], []
    for epoch in range(epochs + int(tail > 0)):
        ensure_active(cancel)
        order = array("I", range(n))
        if order.itemsize != 4:
            raise RuntimeError("unsupported VR sampler index size")
        rng = random.Random(step_seed(seed, "advantage-epoch-order", epoch))
        rng.shuffle(order)
        canonical = order
        if sys.byteorder != "little":
            canonical = order[:]
            canonical.byteswap()
        if tail:
            prefix = base.copy()
            prefix.update(b"partial-epoch\0" + struct.pack("<2Q", epoch, tail))
            prefix.update(memoryview(canonical)[:tail])
            prefixes.append(prefix.hexdigest())
        if epoch < epochs:
            seal = base.copy()
            seal.update(struct.pack("<Q", epoch))
            seal.update(canonical)
            hashes.append(seal.hexdigest())
            fit.update(seal.digest())
            orders.append(order)
        else:
            fit.update(prefix.digest())
            orders.append(order[:tail])
    return AdvantageEpochPlan(tuple(orders), batch, steps, n * epochs + tail, fit.hexdigest(), tuple(hashes), tuple(prefixes))


@dataclass(frozen=True)
class AdvantageSample:
    observation: bytes
    target: tuple[float, ...]
    count: int


@dataclass(frozen=True)
class AdvantagePlan:
    rows: tuple[AdvantageSample, ...]
    steps: int
    batch_size: int
    seen: int
    unique: int
    normalizer: float
    sha256: str

    def batch(self, step):
        if not 0 <= step < self.steps:
            raise IndexError("invalid VR Advantage step")
        start = step * self.batch_size
        return self.rows[start:start + self.batch_size]


@dataclass(frozen=True)
class RowAdvantagePlan:
    rows: tuple
    order: array
    steps: int
    batch_size: int
    sha256: str
    prefix_sha256: str = ""
    normalizer = None

    @property
    def seen(self):
        return len(self.rows)

    def batch(self, step):
        if not 0 <= step < self.steps:
            raise IndexError("invalid VR Advantage step")
        start = step * self.batch_size
        return [self.rows[i] for i in self.order[start:start + self.batch_size]]


def plan_advantage_rows(rows, steps, batch, seed, prefix_steps=0):
    """Draw distinct row indices per step; rows may recur across steps."""
    if steps < 1 or batch < 1 or not 0 <= prefix_steps < steps:
        raise ValueError("invalid VR Advantage row budget")
    receipt = hashlib.sha256(b"pokerlab-vr-advantage-rows-v2\0")
    prefix = receipt.copy() if prefix_steps else None
    if prefix is not None:
        prefix.update(struct.pack("<3Q", prefix_steps, batch, seed))
    receipt.update(struct.pack("<3Q", steps, batch, seed))
    data = []
    for obs, target in rows:
        # Shard validation has already checked legal slots and the wire schema.
        if not obs or len(target) != 6 or not all(math.isfinite(x) for x in target):
            raise ValueError("invalid VR Advantage row")
        packed = struct.pack("<I6d", len(obs), *target)
        receipt.update(packed)
        receipt.update(obs)
        if prefix is not None:
            prefix.update(packed)
            prefix.update(obs)
        data.append(AdvantageSample(obs, target, 1))
    if len(data) < batch:
        raise ValueError(f"{len(data)} VR Advantage rows cannot fill the requested batch of {batch}")
    receipt.update(struct.pack("<Q", len(data)))
    if prefix is not None:
        prefix.update(struct.pack("<Q", len(data)))
    rng = random.Random(seed)
    population = range(len(data))
    order = array("I")
    for _ in range(steps):
        order.extend(rng.sample(population, batch))
    if order.itemsize != 4:
        raise RuntimeError("unsupported VR sampler index size")
    canonical = order
    if sys.byteorder != "little":
        canonical = order[:]
        canonical.byteswap()
    receipt.update(canonical)
    if prefix is not None:
        prefix.update(memoryview(canonical)[:prefix_steps * batch])
    return RowAdvantagePlan(tuple(data), order, steps, batch, receipt.hexdigest(),
                            "" if prefix is None else prefix.hexdigest())


def plan_advantage(rows, steps, max_batch, seed):
    """Use one plan for R and r; neither fit presents a duplicate input."""
    if steps < 1 or max_batch < 1:
        raise ValueError("invalid VR Advantage budget")
    groups = {}
    seen = 0
    for obs, target in rows:
        if len(target) != 6 or not all(math.isfinite(x) for x in target):
            raise ValueError("invalid VR Advantage target")
        g = groups.get(obs)
        if g is None:
            wire = Observation.FromString(obs)
            if not wire.exact_blind_clock or not 0 < wire.legal < 64 or len(wire.cards) != 7 or len(wire.globals) != 32:
                raise ValueError("invalid VR Advantage observation")
            g = [0, [0.0] * 6, wire.legal]
            groups[obs] = g
        for i, x in enumerate(target):
            if not (g[2] & (1 << i)) and x:
                raise ValueError("nonzero VR Advantage target for an illegal action")
            g[1][i] += x
        g[0] += 1
        seen += 1

    unique = len(groups)
    batch = min(max_batch, unique // steps)
    if batch == 0:
        raise ValueError(f"{unique} unique VR Advantage observations cannot fill {steps} disjoint steps")
    order = random.Random(seed).sample(sorted(groups), batch * steps)
    receipt = hashlib.sha256(b"pokerlab-vr-advantage-fit-v1\0")
    receipt.update(struct.pack("<4Q", steps, batch, unique, seen))
    selected = []
    for obs in order:
        count, totals, _ = groups[obs]
        target = tuple(x / count for x in totals)
        if not all(math.isfinite(x) for x in target):
            raise ValueError("non-finite aggregated VR Advantage target")
        receipt.update(struct.pack("<IQ6d", len(obs), count, *target))
        receipt.update(obs)
        selected.append(AdvantageSample(obs, target, count))
    return AdvantagePlan(tuple(selected), steps, batch, seen, unique, seen/unique, receipt.hexdigest())
