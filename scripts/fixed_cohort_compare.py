"""Run one predeclared read-only holdout at G2/G4/G8, including an active candidate."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

from .fixed_cohort_finalize import completed_training_source
from .full_cfr import commit_json, demand, read_json, wait_for_pilot


def binary_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_id(directory):
    manifest, = directory.glob("run-*/manifest.json")
    return manifest.parent.name


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--control", type=Path, required=True, help="control launcher directory")
    p.add_argument("--candidate", type=Path, required=True, help="candidate launcher directory")
    p.add_argument("--rival-manifest", type=Path, required=True)
    p.add_argument("--rival-sha256", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--seeds", type=int, default=1024)
    p.add_argument("--workers", type=int, default=96)
    p.add_argument("--out", type=Path, default=Path("runs"))
    args = p.parse_args()
    binary, candidate = args.binary.resolve(), args.candidate.resolve()
    root = Path(tempfile.mkdtemp(prefix="fixed-cohort-paired.", dir=args.out)).resolve()
    run = run_id(candidate)
    common = [str(binary), "audit-cohort-holdout", "--control", run_id(args.control), "--candidate", run,
              "--rival-manifest", str(args.rival_manifest.resolve()), "--rival-sha256", args.rival_sha256,
              "--seed", str(args.seed), "--seeds", str(args.seeds), "--workers", str(args.workers),
              "--device", "cpu", "--timeout", "2h", "--out", str(root)]
    points = (2, 4, 8)
    plan = {"command": common, "iterations": points, "binary_sha256": binary_sha256(binary),
            "primary": "G8 3-max, equally weighted across all lines and both lineups"}
    commit_json(root / "plan.json", plan)
    print(root, flush=True)
    reports = {}
    for g in points:
        if g == 8:
            launch = read_json(candidate / "launch.json")
            wait_for_pilot(launch["pid"], str(candidate), timeout_seconds=8 * 60 * 60 + 120)
            completed_training_source(candidate)
        demand(binary_sha256(binary) == plan["binary_sha256"], "holdout binary changed")
        with (root / f"g{g}.log").open("x") as log:
            cmd = [*common, "--iteration", str(g)]
            subprocess.run(cmd, check=True, stdout=log, stderr=log, timeout=2 * 60 * 60 + 30)
        report, = root.glob(f"cohort-holdout-g{g}-*/report.json")
        reports[str(g)] = str(report.relative_to(root))
        print(report, flush=True)
    commit_json(root / "receipt.json", {"plan": plan, "reports": reports})


if __name__ == "__main__":
    main()
