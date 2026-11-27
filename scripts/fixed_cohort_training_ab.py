"""Train three separate G2 pilots, adding one change at a time after the CUDA audit."""

import argparse
import os
from pathlib import Path
import select
import subprocess
import tempfile

from .fixed_cohort_compare import binary_sha256, run_id
from .fixed_cohort_finalize import completed_training_source
from .full_cfr import commit_json, demand, read_json


def wait_for_training_wrapper(directory):
    # The launcher writes the exit receipt and runs the CUDA audit after its
    # training child exits. Wait on the launcher, not the training child.
    report = directory / "final-audit" / "report.json"
    if not report.is_file():
        child = read_json(directory / "launch.json")["pid"]
        proc = Path("/proc") / str(child)
        demand(str(directory).encode() in (proc / "cmdline").read_bytes(), "cannot identify source training process")
        parent = int(next(x.split()[1] for x in (proc / "status").read_text().splitlines() if x.startswith("PPid:")))
        demand(hasattr(os, "pidfd_open") and parent > 1, "cannot wait on the CUDA launcher")
        fd = os.pidfd_open(parent)
        try:
            demand(str(directory).encode() in (proc / "cmdline").read_bytes(), "source exited during launch verification")
            print(f"Waiting on launcher {parent} for the current training and CUDA audit", flush=True)
            demand(bool(select.select([fd], [], [], 9 * 60 * 60)[0]), "source launcher did not finish")
        finally:
            os.close(fd)
    manifest, source, _, _ = completed_training_source(directory)
    demand(source["status"]["run"] == read_json(report)["source_run"] == manifest.parent.name,
           "source CUDA audit did not complete")


def arm_command(binary, original, directory, seed, stable, common):
    demand(original[1] == "run" and "--population-fixed-lines" in original
           and "--population-average-policy" in original and "--population-late-coverage" in original
           and "--exact-blind-clock" in original and "--stable-advantage-inference" not in original
           and "--common-rollout-rng" not in original, "unexpected base training recipe")
    cmd = [str(binary), *original[1:], "--full-tournament-regret=false"]
    budget = {"--out": directory, "--seed": seed, "--iterations": 2, "--population-replay": 2,
              "--roots": 1024, "--strategy-roots": 4096, "--steps": 2048, "--policy-steps": 2048,
              "--eval-seeds": 256, "--http": "", "--timeout": "2h", "--resident-checkpoints": 12,
              # The source enables its quota from G3 onward. A G2-only run
              # must leave it off (a start after the end is rejected).
              "--advantage-opening-start": 0, "--advantage-opening-quota": 0}
    for flag, value in budget.items():
        demand(cmd.count(flag) == 1, f"expected one {flag}")
        cmd[cmd.index(flag) + 1] = str(value)
    if stable:
        cmd.append("--stable-advantage-inference")
    if common:
        demand(stable, "RNG trial requires the already matched inference path in both arms")
        cmd.append("--common-rollout-rng")
    return cmd


def invoke(cmd, log_path, timeout):
    with log_path.open("x") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=log, timeout=timeout)


def verify_arm(directory, stable, common, seed):
    run = run_id(directory)
    manifest = read_json(directory / run / "manifest.json")
    opts, status = manifest["options"], manifest["status"]
    demand(status["stage"] == "complete" and len(status["models"]) == 2
           and not (directory / run / "selected-policy.json").exists()
           and opts["Seed"] == seed and opts["TrainBatch"] == 64 and opts["population_size"] == 5
           and not opts.get("advantage_opening_quota")
           and opts.get("stable_advantage_inference", False) == stable
           and opts.get("common_rollout_rng", False) == common, "wrong/incomplete pilot cohort")
    for gen in status["models"]:
        pop = gen["population"]
        demand(len(pop["candidates"]) == 5 and not pop["champion"], "pilot selected or removed a line")
        for c in pop["candidates"]:
            m = c["member"]
            demand(m["advantage"]["model"].get("stable_advantage_inference", False) == stable
                   and m["dataset_stages"][0].get("common_rollout_rng", False) == common,
                   "pilot receipts do not match the planned change")
    return run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--after", type=Path, required=True, help="source CUDA launcher directory")
    p.add_argument("--rival-manifest", type=Path, required=True)
    p.add_argument("--rival-sha256", required=True)
    p.add_argument("--train-seed", type=int, required=True)
    p.add_argument("--holdout-seeds", type=int, nargs=2, required=True)
    p.add_argument("--out", type=Path, default=Path("runs"))
    args = p.parse_args()
    binary, source = args.binary.resolve(), args.after.resolve()
    original = read_json(source / "plan.json")["command"]
    demand(len({int(original[original.index("--seed") + 1]), args.train_seed, *args.holdout_seeds}) == 4,
           "training and arena seeds must be independent of the original training seed")
    demand(os.environ.get("PYTORCH_ALLOC_CONF") == "per_process_memory_fraction:0.25",
           "require the pinned CUDA allocator cap")
    root = Path(tempfile.mkdtemp(prefix="fixed-cohort-training-ab.", dir=args.out)).resolve()
    arms = (("control", False, False), ("stable-inference", True, False), ("common-rollout-rng", True, True))
    commands = {name: arm_command(binary, original, root / name, args.train_seed, stable, common)
                for name, stable, common in arms}
    holdouts = [(arms[i][0], arms[i + 1][0], seed) for i, seed in enumerate(args.holdout_seeds)]
    plan = {"protocol": "fixed-cohort-single-change-g2-pilots-v1", "binary_sha256": binary_sha256(binary),
            "await_cuda_audit": str(source), "runs": commands, "paired_tests": holdouts,
            "rival_manifest": str(args.rival_manifest.resolve()), "rival_sha256": args.rival_sha256,
            "holdout_blocks": 1024, "primary": "G2 3-max over all 5 lines and both lineups; pilot, not G8"}
    commit_json(root / "plan.json", plan)
    print(root, flush=True)
    wait_for_training_wrapper(source)
    runs, reports = {}, {}
    for i, (name, stable, common) in enumerate(arms):
        demand(binary_sha256(binary) == plan["binary_sha256"], "pilot binary changed")
        print(f"Training {name}", flush=True)
        directory = root / name
        directory.mkdir()
        invoke(commands[name], directory / "training.log", 2 * 60 * 60 + 30)
        runs[name] = verify_arm(directory, stable, common, args.train_seed)
        print(name, runs[name], flush=True)
        if i == 0:
            continue
        control, candidate, seed = holdouts[i - 1]
        invoke([str(binary), "audit-cohort-holdout", "--control", runs[control], "--candidate", runs[candidate],
                "--iteration", "2", "--seed", str(seed), "--device", "cuda", "--python", ".venv-cuda/bin/python",
                "--rival-manifest", plan["rival_manifest"], "--rival-sha256", plan["rival_sha256"],
                "--seeds", str(plan["holdout_blocks"]), "--workers", "96", "--out", str(directory)],
               directory / "holdout.log", 2 * 60 * 60 + 30)
        report, = directory.glob("cohort-holdout-g2-*/report.json")
        reports[name] = str(report.relative_to(root))
        print(report, flush=True)
    commit_json(root / "receipt.json", {"runs": runs, "reports": reports})


if __name__ == "__main__":
    main()
