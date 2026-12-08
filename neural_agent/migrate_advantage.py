"""One-line offline teacher transfer. Reads/writes only scoped artifact links."""
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
import torch

from .artifacts import ArtifactCache, digest, upload
from .model_bundle import LEGACY, export_graph, parity
from .network import (
    EXACT_CLOCK_SCHEMA, STRUCTURED, STRUCTURED_BLOCKS, STRUCTURED_FFN, STRUCTURED_WIDTH,
    batch_observations, enlarge_advantage,
)
from .proto import lab_pb2 as pb
from .worker import Worker


def calibration(shards, cache, rng):
    samples, seen = [], set()
    for i, link in enumerate(shards):
        rows = []
        with cache.fetch(pb.ArtifactLink(**link), retain=False) as path:
            for batch in pq.ParquetFile(path).iter_batches(columns=["observation"], batch_size=2048):
                rows.extend(batch[0].to_pylist())
        rows = sorted(set(rows) - seen)
        sample = rng.sample(rows, min(len(rows), 128))
        seen.update(sample)
        samples.append((i % 2, sample))
    parts = [[raw for b, rows in samples if b == k for raw in rows] for k in (0, 1)]
    if min(map(len, parts)) < 256:
        raise ValueError("too few disjoint examples for teacher transfer")
    return [[batch_observations(rows[i:i+32], torch.device("cpu"), True) for i in range(0, len(rows), 32)]
            for rows in parts]


def evaluate(teacher, student, batches):
    student.eval()
    student.use_training_encoder_path()
    raw = decisions = 0.
    with torch.inference_mode():
        for batch in batches:
            a, b = parity(teacher(*batch), student(*batch), batch[-1])
            raw, decisions = max(raw, a), max(decisions, b)
    return raw, decisions


def aligned(scores):
    raw, decisions = scores
    return raw <= 2e-5 and decisions <= 2e-3


def main():
    request = json.load(sys.stdin)
    torch.set_num_threads(request["threads"])
    torch.set_num_interop_threads(1)
    torch.manual_seed(request["seed"])
    model = pb.Model(**request["model"])
    if model.architecture or model.head != "advantage" or not model.exact_blind_clock or not model.stable_advantage_inference:
        raise ValueError("migration requires a pinned legacy direct Advantage teacher")
    rules = request["rules"]
    if rules.get("starting_stack") != 500 or rules.get("starting_players", 3) != 3:
        raise ValueError("preservation is certified only on the original 1500-chip profile")
    with TemporaryDirectory(prefix="pokerlab-migration-") as tmp:
        root = Path(tmp)
        cache = ArtifactCache(root, 0)
        teacher = Worker(torch.device("cpu"), 1, cache).load(model, pb.ArtifactLink(**request["weight"]))
        train, holdout = calibration(request["shards"], cache, random.Random(request["seed"]))
        student = enlarge_advantage(teacher, rules)
        start = evaluate(teacher, student, holdout)
        final, steps = start, 0
        if not aligned(start):
            optimizer = torch.optim.AdamW(student.parameters(), lr=1e-6)
            for steps in range(1, 33):
                student.train()
                x = train[(steps-1) % len(train)]
                with torch.no_grad():
                    target = teacher(*x)
                error = (student(*x)-target)[x[-1]].square().mean()
                optimizer.zero_grad(set_to_none=True)
                error.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optimizer.step()
                if steps % 8 == 0:
                    final = evaluate(teacher, student, holdout)
                    if aligned(final):
                        break
        if not aligned(final):
            raise ValueError(f"teacher/student preservation check failed: {start=} {final=}")
        meta = dict(schema=EXACT_CLOCK_SCHEMA, head=model.head, profile_id=model.profile_id,
                    stable_advantage_inference=True, width=STRUCTURED_WIDTH, rules=rules, source_sha256=model.id)
        orig, new = root / "teacher.pt", root / "student.pt"
        export_graph(orig, teacher, dict(meta, architecture=LEGACY, blocks=5, ffn=1024), holdout)
        export_graph(new, student, dict(meta, architecture=STRUCTURED, blocks=STRUCTURED_BLOCKS,
                                        ffn=STRUCTURED_FFN), holdout)
        upload(orig, request["teacher_upload"])
        upload(new, request["student_upload"])
        print(json.dumps({"teacher_sha256": digest(orig), "student_sha256": digest(new), "steps": steps,
                          "heldout_rows": sum(len(batch[0]) for batch in holdout),
                          "max_regret_error": final[0], "max_probability_error": final[1]}))


if __name__ == "__main__":
    main()
