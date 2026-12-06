"""Versioned Advantage plans for one sealed VR iteration."""

from array import array
from dataclasses import dataclass
import hashlib
import random
import struct
import sys

from ..cancellation import ensure_active
from .buffers import step_seed


def plan_one_pass(eligible, batch, limit, seed, plan):
    """Uniform shuffled prefix of Q replay, sealed in physical row order."""
    used = min(eligible, batch * limit)
    order = array("I", range(eligible))
    if order.itemsize != 4:
        raise RuntimeError("unsupported VR sampler index size")
    rng = random.Random(seed)
    rng.shuffle(order)
    del order[used:]
    receipt = hashlib.sha256(b"pokerlab-vr-one-pass-v1\0" + bytes.fromhex(plan))
    receipt.update(struct.pack("<4Q", eligible, batch, limit, seed))
    canonical = order
    if sys.byteorder != "little":
        canonical = order[:]
        canonical.byteswap()
    receipt.update(canonical)
    return order, receipt.hexdigest()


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
