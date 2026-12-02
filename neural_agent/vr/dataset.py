"""Verify and decode sealed, ordered VR hand shards."""

from dataclasses import dataclass
import math

import pyarrow.parquet as pq

from ..cancellation import ensure_active
from ..proto.lab_pb2 import Observation


@dataclass(frozen=True, slots=True)
class Strategy:
    observation: bytes
    target: tuple
    iteration: int


@dataclass(frozen=True, slots=True)
class Transition:
    q: bytes
    actor: int
    action: int
    reward: float
    next_q: bytes
    next_observation: bytes
    next_actor: int


SHARD = b"pokerlab-vr-hand-rows-v1"
COLUMNS = [
    "iteration", "episode", "step", "hand", "active", "source",
    "requested_source", "traverser", "aborted", "payoff", "observation",
    "target", "relative_actor", "q_view", "chosen", "done", "reward",
    "next_q_view", "next_actor_view", "next_relative_actor",
]


def _view(data, hand, active):
    row = Observation.FromString(data)
    if (not row.exact_blind_clock or len(row.cards) != 7 or len(row.globals) != 32
            or len(row.history) % 6 or not 0 < row.legal < 64 or row.globals[15] != 1500
            or row.globals[2] != hand or row.globals[1] != active):
        raise ValueError("invalid view in a sealed VR hand")
    return row


def iter_shard(path, iteration, receipt, cancel=None):
    """Yield (focal advantage or nonfocal strategy, transition) for decisions only."""
    file = pq.ParquetFile(path)
    if (file.metadata.metadata or {}).get(b"pokerlab_schema") != SHARD or not set(COLUMNS) <= set(file.schema_arrow.names):
        raise ValueError("unsupported VR hand shard")
    if (receipt["protocol"] != SHARD.decode() or receipt["episodes"] < 1
            or receipt["first"] < 0 or file.metadata.num_rows != receipt["episodes"] + receipt["decisions"]):
        raise ValueError("invalid VR shard receipt")
    counts = dict.fromkeys(("episodes", "forced", "aborted", "backfill", "advantage", "strategy", "decisions"), 0)
    marker, last, step = None, None, 0

    def finish():
        if marker is not None and step == 0:
            counts["aborted" if marker["aborted"] else "forced"] += 1
        if last is not None and not last["done"]:
            raise ValueError("VR hand ended without settlement")

    for batch in file.iter_batches(batch_size=512, columns=COLUMNS):
        ensure_active(cancel)
        for r in batch.to_pylist():
            if r["iteration"] != iteration:
                raise ValueError("VR shard belongs to a different iteration")
            if r["step"] == -1:
                finish()
                payoff = r["payoff"]
                if (r["episode"] != receipt["first"] + counts["episodes"] or r["hand"] < 1
                        or r["active"] not in (2, 3) or r["traverser"] not in range(3)
                        or r["source"] not in range(4) or r["requested_source"] not in range(4)
                        or r["source"] not in (0, r["requested_source"])
                        or r["observation"] or r["q_view"] or r["target"] or r["done"] or r["reward"]
                        or r["next_q_view"] or r["next_actor_view"]
                        or (r["aborted"] and payoff)
                        or (not r["aborted"] and (len(payoff) != 3 or
                            not all(math.isfinite(x) and abs(x) <= 1 for x in payoff) or abs(sum(payoff)) > 1e-12))):
                    raise ValueError("invalid VR episode marker")
                marker, last, step = r, None, 0
                counts["episodes"] += 1
                counts["backfill"] += r["source"] != r["requested_source"]
                continue
            if (marker is None or marker["aborted"] or r["aborted"] or r["payoff"] or r["step"] != step
                    or any(r[k] != marker[k] for k in ("episode", "hand", "active", "source", "requested_source", "traverser"))):
                raise ValueError("out of order or incomplete VR episode")
            obs = _view(r["observation"], r["hand"], r["active"])
            q = _view(r["q_view"], r["hand"], r["active"])
            actor, action, label = r["relative_actor"], r["chosen"], tuple(r["target"])
            if (actor not in range(3) or action not in range(6) or not obs.legal & (1 << action)
                    or q.legal != obs.legal or len(label) != 6
                    or not all(math.isfinite(x) and (obs.legal & (1 << i) or x == 0)
                               for i, x in enumerate(label))
                    or (actor == 0 and r["q_view"] != r["observation"])
                    or (last is not None and (last["done"] or last["next_q_view"] != r["q_view"]
                        or last["next_actor_view"] != r["observation"] or last["next_relative_actor"] != actor))):
                raise ValueError("invalid VR decision row")
            nx, nq, na = r["next_actor_view"], r["next_q_view"], r["next_relative_actor"]
            if r["done"]:
                if nx or nq or na or r["reward"] != marker["payoff"][r["traverser"]]:
                    raise ValueError("invalid VR terminal transition")
            elif not nx or not nq or na not in range(3) or r["reward"] != 0:
                raise ValueError("VR nonterminal transition has no successor")
            if actor == 0:
                supervised = (r["observation"], label)
                counts["advantage"] += 1
            else:
                if min(label) < 0 or abs(sum(label) - 1) > 1e-9:
                    raise ValueError("invalid VR strategy distribution")
                supervised = Strategy(r["observation"], label, iteration)
                counts["strategy"] += 1
            step += 1
            counts["decisions"] += 1
            last = r
            yield supervised, Transition(r["q_view"], actor, action, r["reward"], nq, nx, na)
    finish()
    ensure_active(cancel)
    if any(receipt[k] != v for k, v in counts.items()):
        raise ValueError("VR shard counts differ from the sealed receipt")
