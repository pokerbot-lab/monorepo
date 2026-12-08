"""Run the prespecified end-of-window arena on the last committed champion."""

import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import subprocess

from .full_cfr import commit_json, demand, read_json, summarize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--binary", default="bin/pokerlab-8h-holdout")
    p.add_argument("--confirmed", required=True, type=Path)
    p.add_argument("--python", default=".venv-cuda/bin/python")
    a = p.parse_args()
    plan = read_json(a.root / "plan.json")
    demand(plan["protocol"] == "eight-hour-frozen-five-solo-v1", "incorrect run plan")
    config = plan["holdout"]
    deadline = datetime.fromisoformat(plan["experiment_deadline_utc"])
    training_deadline = datetime.fromisoformat(plan["training_deadline_utc"])
    with (a.root / "holdout.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (a.root / "holdout-summary.json").exists():
            print(a.root / "holdout-summary.json")
            return
        now = datetime.now(timezone.utc)
        if now < training_deadline:
            receipt = read_json(a.root / "training-exit.json")
            demand(receipt["exit_code"] == 0, "training failed before its deadline; resume first")
        remaining = int((deadline - now).total_seconds()) - 30
        demand(remaining >= 180, "not enough time remains for the prespecified holdout")
        manifest, = a.root.glob("run-*/manifest.json")
        output = a.root / "holdout"
        output.mkdir(exist_ok=True)
        settings = read_json(a.confirmed)
        demand(settings["screening_report"] == config["a787_screening"] and settings["passed_confirmation_gate"],
               "different confirmation receipt than the frozen plan")
        args = [
            a.binary, "audit-population-holdout", "--manifest", str(manifest),
            "--control-manifest", config["d560_reference"], "--control-generation", str(config["d560_generation"]),
            "--confirmed-transfer", str(a.confirmed), "--seeds", str(config["paired_blocks_per_lineup"]),
            "--seed", str(config["d560_seed"]), "--second-seed", str(config["a787_seed"]),
            "--workers", "128", "--device", "cuda", "--python", a.python, "--out", str(output),
            "--timeout", f"{remaining}s",
        ]
        for path in config["opponent_manifests"]:
            args += ["--opponent-manifest", path]
        partial = output / "incomplete.json"
        demand(not partial.exists(), "a previous holdout attempt must be inspected before retry")
        with partial.open("x") as f:
            subprocess.run(args, stdout=f, check=True, timeout=remaining + 15)
        result = read_json(partial)
        demand(result["controls"] == [settings["frozen_reference"], settings["frozen_candidate"]],
               "unexpected control checkpoints")
        summary = {"generation": result["committed_generations"], "champion": result["champion"],
                   "candidate": result["candidate"], "report": str(output / "report.json")}
        for key, control in zip(("vs_published_policy", "vs_confirmed_transfer"), result["controls"], strict=True):
            scores = result[key]
            demand(all(s["seed_blocks"] == config["paired_blocks_per_lineup"] for s in scores), "incomplete holdout")
            summary[key] = {"control": control, **summarize(scores)}
        (output / "report.json").hardlink_to(partial)
        partial.unlink()
        commit_json(a.root / "holdout-summary.json", summary)
        print(summary)


if __name__ == "__main__":
    main()
