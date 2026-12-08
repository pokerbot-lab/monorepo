"""Run the predeclared local 0%/10%/30% replay-matched experiment."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess


TRIALS = ((196613, 25273397), (262147, 28026037))
SHARES = (10, 30)
BLOCKS = 2048
RIVALS = (
    "runs/learned-opponents.6p3oSO/seed-104729/run-1685360155/manifest.json",
    "runs/learned-opponents.6p3oSO/seed-130363/run-3241238333/manifest.json",
)

RUN_FLAGS = (
    "--iterations", "3", "--roots", "8192", "--strategy-roots", "4096", "--workers", "16",
    "--shard-size", "512", "--traverse-root-workers", "128", "--traverse-rollout-workers", "384",
    "--inference-batch", "2048", "--batch-wait", "1ms", "--inference-timeline",
    "--steps", "256", "--train-batch", "64", "--reservoir", "150000",
    "--optimizer-checkpoint-every", "64", "--dataset-mib", "768",
    "--eval-seeds", "256", "--policy-validation-roots", "256", "--league-size", "2",
    "--league-eval-seeds", "128", "--teacher-gate-seeds", "512",
    "--advantage-opening-quota", "8", "--advantage-opening-start", "3",
)


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    staging = path.with_suffix(".partial")
    staging.write_text(json.dumps(data, indent=2) + "\n")
    staging.replace(path)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def preflight():
    for key in ("POKERLAB_POSTGRES_DSN", "POKERLAB_S3_ENDPOINT", "POKERLAB_S3_ACCESS_KEY", "POKERLAB_S3_SECRET_KEY"):
        require(bool(os.environ.get(key)), f"missing {key}")
    info = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    )
    free, util = map(int, info.strip().split(","))
    require(free >= 5120 and util <= 35, f"GPU busy ({free} MiB free, {util}% utilization); use the same --out when idle")
    require(shutil.disk_usage(Path.cwd()).free >= 8 << 30, "need at least 8 GiB free for local run artifacts")


def completed(path):
    return path.exists() and load(path)["status"]["stage"] == "complete"


def run_dir(parent):
    dirs = [p for p in parent.glob("run-*") if p.is_dir()]
    require(len(dirs) <= 1, f"ambiguous run directory in {parent}")
    return dirs[0] if dirs else None


def run_training(binary, python, dest, args):
    print(f"train {dest}", flush=True)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "console.log").open("a") as log:
        subprocess.run(
            [binary, "run", "--http", "", "--python", python, "--api-restarts", "2", "--timeout", "18m", *args],
            stdout=log, stderr=subprocess.STDOUT, check=True,
        )


def controls(binary, python, work, seed):
    dest = work / "share-00"
    root = run_dir(dest)
    if root is None:
        run_training(binary, python, dest, ["--out", str(dest), "--device", "cuda", "--seed", str(seed), *RUN_FLAGS])
        root = run_dir(dest)
    elif not completed(root / "manifest.json"):
        run_training(binary, python, dest, ["--resume", root.name])
    require(root is not None and completed(root / "manifest.json"), f"missing complete control for {seed}")
    path = root / "manifest.json"
    m = load(path)
    require(m["options"]["Seed"] == seed and m["options"]["Iterations"] == 3 and not m["options"].get("frozen_prefix"),
            f"unexpected control options in {path}")
    require(all(not g.get("training_opponents") for g in m["status"]["models"]), f"control used scripted opponents: {path}")
    return path, m


def regret(generation):
    return next(d for d in generation["dataset_stages"] if d["kind"] == "regret")


def branch(binary, python, work, control, share):
    dest = work / f"share-{share:02d}"
    raw = regret(control["status"]["models"][2])["examples"]
    require(raw > 0, "control had no new regret rows")
    root = run_dir(dest)
    if root is None:
        info = subprocess.check_output(
            [binary, "fork-run", "--out", str(dest), "--source", control["status"]["run"], "--through", "2",
             "--training-opponent-share", str(share / 100), "--advantage-current-replay-cap", str(raw)],
            text=True,
        )
        r = json.loads(info)
        root = Path(r["directory"]).relative_to(Path.cwd())
        save(dest / "fork.json", r)
    manifest = root / "manifest.json"
    if not completed(manifest):
        run_training(binary, python, dest, ["--resume", root.name])
    m = load(manifest)
    opts, status = m["options"], m["status"]
    baseline = control["status"]
    require(status["stage"] == "complete" and len(status["models"]) == 3 and status["recovered_generations"] == 2,
            f"invalid fork completion: {manifest}")
    require(opts["training_opponent_share"] == share / 100 and opts["advantage_current_replay_cap"] == raw
            and opts["Seed"] == control["options"]["Seed"] and opts["frozen_prefix"]["source_run"] == baseline["run"],
            f"incorrect treatment options: {manifest}")
    allowed = {"Directory", "frozen_prefix", "training_opponent_share", "training_opponent_start", "advantage_current_replay_cap"}
    same_settings = all(opts.get(k) == control["options"].get(k) for k in (opts.keys() | control["options"].keys()) - allowed)
    require(same_settings, f"fork changed training settings other than the overlay and cap: {manifest}")
    prefix = json.dumps(status["models"][:2]).replace(f"/runs/{status['run']}/", f"/runs/{baseline['run']}/")
    require(json.loads(prefix) == baseline["models"][:2], f"fork did not reuse the exact prefix: {manifest}")
    g = status["models"][2]
    plan = g["advantage"]["advantage_replay_cap"]
    require(plan == {"iteration": 3, "current_rows": regret(g)["examples"], "max_rows": raw}, "unexpected cap receipt")
    require(plan["current_rows"] >= raw and g["advantage"]["seen"] == baseline["models"][2]["advantage"]["seen"],
            f"unmatched replay in {manifest}; do not score this cell as a matched arm")
    return manifest, m


def audit(binary, python, audit_seed, base, manifest, work):
    report = work / "matched-stage-audit.json"
    if report.exists():
        data = load(report)
    else:
        print(f"audit {manifest}", flush=True)
        args = [binary, "audit-policy", "--matched-stages", "--manifest", str(manifest), "--control-manifest", str(base),
                "--generation", "3", "--control", "3", "--device", "cuda", "--python", python, "--workers", "128",
                "--seeds", str(BLOCKS), "--seed", str(audit_seed), "--timeout", "16m"]
        for r in RIVALS:
            args.extend(["--opponent-manifest", r])
        env = dict(os.environ)
        env.pop("POKERLAB_POSTGRES_DSN", None)
        with (work / "audit.log").open("a") as log:
            data = json.loads(subprocess.check_output(args, env=env, stderr=log, text=True))
    match = data["matched_stage_audit"]
    require([a["name"] for a in match["arms"]] == ["policy", "latest_advantage", "admitted_teacher_mixture"]
            and all(len(a["results"]) == 6 and all(s["seed_blocks"] == BLOCKS for s in a["results"]) for a in match["arms"]),
            "unexpected audit arms or deal counts")
    require([o["manifest"] for o in match["opponents"]] == list(RIVALS), "frozen opponent paths changed")
    require(data["student_checkpoint"] == load(manifest)["status"]["models"][2]["policy"]["model"]["id"]
            and data["control_checkpoint"] == load(base)["status"]["models"][2]["policy"]["model"]["id"]
            and data["options"]["seed"] == audit_seed,
            "incorrect file-to-checkpoint provenance in audit")
    if not report.exists():
        save(report, data)
    return report, data


def execute(opt):
    plan_path = opt.out / "comparison-plan.json"
    plan = json.loads(json.dumps(dict(
        trials=[{"train_seed": train, "audit_seed": audit_seed} for train, audit_seed in TRIALS],
        shares_percent=(0, *SHARES), blocks=BLOCKS, prefix_generation=2, opponent_manifests=RIVALS,
        current_replay_cap="current regret rows of each same-seed share-00 control",
        run_flags=RUN_FLAGS, acceptable_guard_loss_pp=1,
    )))
    if plan_path.exists():
        require(load(plan_path) == plan, f"refusing to change the plan in {opt.out}")
    else:
        save(plan_path, plan)
    preflight()
    summary = []
    for seed, arena_seed in TRIALS:
        work = opt.out / f"seed-{seed}"
        control_file, control = controls(opt.binary, opt.python, work, seed)
        base = regret(control["status"]["models"][2])
        prefix = None
        for share in SHARES:
            manifest, m = branch(opt.binary, opt.python, work, control, share)
            actual_prefix = m["options"]["frozen_prefix"]
            require(actual_prefix["through_generation"] == 2 and (prefix is None or actual_prefix == prefix),
                    f"treatments used different frozen prefixes for {seed}")
            prefix = actual_prefix
            final = m["status"]["models"][2]
            phase = regret(final)
            report, result = audit(opt.binary, opt.python, arena_seed, control_file, manifest, manifest.parent.parent)
            student = result["matched_stage_audit"]["arms"][0]["results"]
            guards = [s for s in student if s["lineup"].startswith(("random ", "frozen seeds "))]
            require(len(guards) == 4, "missing robustness lineups")
            guard_lower = min(s["delta_pct_points_ci95"][0] for s in guards)
            row = dict(
                training_seed=seed, share_percent=share, candidate_manifest=str(manifest), control_manifest=str(control_file),
                report=str(report), current_rows_cap=base["examples"], current_rows_raw=phase["examples"],
                frozen_prefix_sha256=prefix["sha256"],
                regret_wall_seconds=phase["seconds"], control_regret_wall_seconds=base["seconds"],
                regret_gpu_rows=phase["inference"]["queries"], control_regret_gpu_rows=base["inference"]["queries"],
                teacher_rejected=bool(final.get("teacher_gate", {}).get("rejected")),
                policy_guard_worst_lower_bound_pp=guard_lower,
                policy_guard_noninferiority=guard_lower >= -plan["acceptable_guard_loss_pp"],
            )
            summary.append(row)
            save(opt.out / "summary.json", summary)
            for s in student:
                print(seed, f"{share}%", s["lineup"], f"{s['delta_pct_points']:+.2f} pp",
                      [round(v, 2) for v in s["delta_pct_points_ci95"]], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="experiment directory; reuse it to continue")
    parser.add_argument("--binary", default="./bin/pokerlab-matched-stages")
    parser.add_argument("--python", default=".venv-cuda/bin/python")
    opt = parser.parse_args()
    try:
        opt.out = opt.out.resolve().relative_to(Path.cwd())
        opt.out.mkdir(parents=True, exist_ok=True)
        with (opt.out / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            execute(opt)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as e:
        parser.exit(1, f"{e}\n")


if __name__ == "__main__":
    main()
