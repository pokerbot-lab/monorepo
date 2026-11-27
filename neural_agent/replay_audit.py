"""Local, opt-in Advantage fit diagnostics; never alters the sampler."""

import hashlib
import json
import struct

from .cancellation import ensure_active
from .optimizer import checkpoint_file


CURVE_STEPS = (256, 1024, 4096)


class AdvantageReplayAudit:
    def __init__(self, rows, output):
        # The reservoir and opening buckets reference the same tuple objects.
        # Index by row position, not contents: identical rows can both draw.
        self.index = {id(row): i for i, row in enumerate(rows)}
        self.rows = set()
        self.observations = set()
        self.digest = hashlib.sha256()
        self.draws = 0
        self.output = output
        self.milestones = []

    def record(self, batch):
        positions = [self.index[id(row)] for row in batch]
        self.digest.update(struct.pack(f"<{len(positions)}I", *positions))
        self.rows.update(positions)
        self.observations.update(row[0] for row in batch)
        self.draws += len(batch)

    def snapshot(self, step, model, loss, cancel):
        path = self.output.with_name(f"{self.output.stem}.step-{step:04d}.pt")
        with checkpoint_file(path.parent, model, cancel) as (temp, sha):
            ensure_active(cancel)
            path.hardlink_to(temp)
        self.report(step, model_path=path, sha=sha, loss=loss)

    def report(self, step, model_path, sha, loss):
        self.milestones.append({
            "steps": step,
            "model_path": str(model_path),
            "sha256": sha,
            "mean_training_loss": loss,
            "draws": self.draws,
            "distinct_rows": len(self.rows),
            "distinct_observations": len(self.observations),
            "ordered_positions_sha256": self.digest.hexdigest(),
        })

    def finish(self):
        with self.output.with_suffix(".replay.json").open("x") as f:
            json.dump(self.milestones, f, allow_nan=False, indent=2)
            f.write("\n")
