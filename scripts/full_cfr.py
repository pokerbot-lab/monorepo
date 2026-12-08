"""Continue the completed eight-generation CUDA pilot and select on separate arenas."""

import argparse
import json
import math
import os
from pathlib import Path
import select
import shutil
import subprocess


REFERENCE = "runs/train-opening-quota.4xdFKj/run-3634885166/manifest.json"
REFERENCE_SHA = "9df2dc32c9e50fed7c02c44ac58c026ab937b04c6343156ea0a202b598959f41"
RIVALS = (
    "runs/learned-opponents.6p3oSO/seed-104729/run-1685360155/manifest.json",
    "runs/learned-opponents.6p3oSO/seed-130363/run-3241238333/manifest.json",
)
SELECTION_SEED, HOLDOUT_SEED = 61734823, 172489723
SELECTION_BLOCKS, HOLDOUT_BLOCKS = 1024, 8192
NONINFERIORITY_PP = -2.0
MILESTONES = (8, 16, 24, 32)
LINEUPS = (
    "random 3-max", "push/fold + pressure 3-max", "tight HU",
    "frozen seeds 104729 + 104729 3-max",
    "frozen seeds 104729 + 130363 3-max",
    "frozen seeds 130363 + 130363 3-max",
)


def demand(condition, message):
    if not condition:
        raise ValueError(message)


def commit_json(path, value):
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
    os.link(tmp, path)  # no overwrite of a prior receipt
    tmp.unlink()


def read_json(path):
    return json.loads(path.read_text())


def wait_for_pilot(pid, marker, timeout_seconds=65 * 60):
    if not pid:
        return
    demand(hasattr(os, "pidfd_open"), "--after-pid requires a Linux Python build with pidfd_open (use system python3)")
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        return
    try:
        try:
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes()
        except FileNotFoundError:
            return
        if cmd:
            demand(marker.encode() in cmd, "pilot PID does not match the expected run")
        print(f"Waiting for pilot process {pid} to exit (one kernel event; no polling)", flush=True)
        demand(bool(select.select([fd], [], [], timeout_seconds)[0]), "pilot did not finish within its allotted time")
    finally:
        os.close(fd)


def validate_manifest(path, generation):
    m = read_json(path)
    s, opts = m["status"], m["options"]
    demand(s["stage"] == "complete" and opts["Iterations"] == generation, f"incomplete run at {path}")
    history = s["models"]
    demand([g["iteration"] for g in history] == list(range(1, generation + 1)), "missing published generation")
    demand(opts["Seed"] == 314159 and opts["TrainBatch"] == 64 and opts["policy_width"] == 256
           and opts["policy_blocks"] == 5 and opts["teacher_gate_prior"], "unexpected training recipe")
    return m


def extend(binary, old, end, out, python):
    destination = out / f"through-{end}"
    destination.mkdir()
    demand(shutil.disk_usage(destination).free >= 8 * (1 << 30), "less than 8 GiB free for the next frontier")
    source = old["status"]["run"]
    fork_cmd = [binary, "fork-run", "--source", source, "--extend-to", str(end),
                "--out", str(destination), "--timeout", "10m"]
    branch = json.loads(subprocess.check_output(fork_cmd, text=True, timeout=620))
    demand(branch["frozen_prefix"]["source_run"] == source
           and branch["frozen_prefix"]["through_generation"] == old["options"]["Iterations"], "wrong frozen prefix")
    commit_json(destination / "fork-receipt.json", branch)
    print(f"Continuing {source} as {branch['run_id']} through generation {end}", flush=True)
    train_cmd = [binary, "run", "--resume", branch["run_id"], "--python", python,
                 "--http", old["options"]["HTTP"], "--grpc", old["options"]["GRPC"],
                 "--api-restarts", "2", "--timeout", "2h" if end == 16 else "4h"]
    with (destination / "console.log").open("x") as log:
        subprocess.run(train_cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    new_path = Path(branch["directory"]) / "manifest.json"
    new = validate_manifest(new_path, end)
    for k, v in old["options"].items():
        if k not in ("Directory", "Iterations", "frozen_prefix"):
            demand(new["options"].get(k) == v, f"continuation changed the training recipe: {k}")
    for a, b in zip(old["status"]["models"], new["status"]["models"]):
        for head in ("policy", "advantage"):
            demand(a[head]["model"]["id"] == b[head]["model"]["id"], "continuation changed inherited weights")
    return new_path, new


def summarize(scores, lineups=LINEUPS):
    demand(tuple(s["lineup"] for s in scores) == tuple(lineups), "unexpected arena lineups")
    values, lower, half = [], [], []
    for s in scores:
        d = s["delta_pct_points"]
        lo, hi = s["delta_pct_points_ci95"]
        demand(all(map(math.isfinite, (d, lo, hi))) and lo <= d <= hi, "invalid paired interval")
        values.append(d)
        lower.append(lo)
        half.append(max(d - lo, hi - d))
    mean = sum(values) / len(values)
    # The six lineups derive disjoint seed blocks; combine their approximate
    # paired standard errors for the predeclared equally weighted mean.
    h = math.sqrt(sum(x * x for x in half)) / len(half)
    return {"mean_delta_pp": mean, "mean_delta_ci95_pp": [mean - h, mean + h],
            "worst_delta_pp": min(values), "worst_lower_bound_pp": min(lower)}


def selection_rank(summary):
    worst, mean = summary["worst_delta_pp"], summary["mean_delta_pp"]
    if worst >= NONINFERIORITY_PP:
        return 1, mean, worst
    return 0, worst, mean


def passes_holdout(summary):
    return (summary["worst_lower_bound_pp"] >= NONINFERIORITY_PP
            and summary["mean_delta_ci95_pp"][0] > 0)


def arena(binary, python, manifest, generation, sha, seed, blocks, dest):
    cmd = [binary, "audit-policy", "--student-only", "--manifest", str(manifest), "--generation", str(generation),
           "--control-manifest", REFERENCE, "--control", "2", "--device", "cuda", "--python", python,
           "--workers", "128", "--seeds", str(blocks), "--seed", str(seed), "--timeout", "18m"]
    for rival in RIVALS:
        cmd += ["--opponent-manifest", rival]
    env = dict(os.environ)
    env.pop("POKERLAB_POSTGRES_DSN", None)
    raw = json.loads(subprocess.check_output(cmd, env=env, timeout=1100, text=True))
    demand(raw["student_checkpoint"] == sha and raw["control_checkpoint"] == REFERENCE_SHA, "wrong arena weights")
    demand(raw["device"].startswith("cuda") and raw["options"]["seed"] == seed, "unexpected arena settings")
    demand([o["training_seed"] for o in raw["learned_policy_audit"]["opponents"]] == [104729, 130363],
           "wrong learned opponents")
    scores = raw["arms"][0]["results"] + [l["student_vs_control"] for l in raw["learned_policy_audit"]["lineups"]]
    demand(all(s["seed_blocks"] == blocks for s in scores), "incorrect paired arena sample size")
    summary = summarize(scores)
    commit_json(dest, raw)
    print(f"Generation {generation}, arena seed {seed}: {summary}", flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--binary", required=True, type=Path)
    p.add_argument("--python", default=".venv-cuda/bin/python")
    p.add_argument("--after-pid", type=int, help="optional PID of the pilot's train+audit process")
    a = p.parse_args()
    binary = str(a.binary.resolve())
    a.out.mkdir(parents=True, exist_ok=True)
    plan_path = a.out / "plan.json"
    plan = {
        "source": str(a.pilot), "seed": 314159, "training_checkpoints": MILESTONES,
        "reference": REFERENCE, "rivals": RIVALS, "lineups": LINEUPS, "noninferiority_floor_pp": NONINFERIORITY_PP,
        "selection": {"arena_seed": SELECTION_SEED, "blocks_per_lineup": SELECTION_BLOCKS,
                      "eligible": "8, 16, 24, 32 and final local incumbent, deduplicated",
                      "rank": "highest mean among worst delta >= -2 pp; otherwise highest worst delta; earlier generation wins exact ties"},
        "holdout": {"arena_seed": HOLDOUT_SEED, "blocks_per_lineup": HOLDOUT_BLOCKS,
                    "pass": "mean paired CI lower bound > 0 and every lineup's lower bound >= -2 pp"},
    }
    if plan_path.exists():
        demand(set(p.name for p in a.out.iterdir()) == {"plan.json"}, "output already has training or arena artifacts")
        demand(read_json(plan_path) == json.loads(json.dumps(plan)), "output already has a different plan")
    else:
        demand(not any(a.out.iterdir()), "output directory is not empty")
        commit_json(plan_path, plan)
    wait_for_pilot(a.after_pid, a.pilot.parent.parent.name)
    m = validate_manifest(a.pilot, 8)
    _, m = extend(binary, m, 16, a.out, a.python)
    path, m = extend(binary, m, 32, a.out, a.python)
    history = m["status"]["models"]
    candidates = set(MILESTONES)
    local = [g["iteration"] for g in history if g.get("promoted")]
    if local:
        candidates.add(local[-1])
    dev, seen = [], set()
    for generation in sorted(candidates):
        model = history[generation - 1]["policy"]["model"]
        if model["id"] in seen:
            continue
        seen.add(model["id"])
        metrics = arena(binary, a.python, path, generation, model["id"], SELECTION_SEED, SELECTION_BLOCKS,
                        a.out / f"selection-generation-{generation:02d}.json")
        dev.append({"generation": generation, "model": model, "metrics": metrics})
    picked = max(dev, key=lambda x: selection_rank(x["metrics"]))
    selection = {"source": str(path), "candidates": dev, "locked_before_holdout": picked}
    commit_json(a.out / "selection.json", selection)
    result = arena(binary, a.python, path, picked["generation"], picked["model"]["id"], HOLDOUT_SEED,
                   HOLDOUT_BLOCKS, a.out / "holdout.json")
    promote = passes_holdout(result)
    commit_json(a.out / "decision.json", {"candidate": picked, "holdout": result,
                                        "verified_replacement": promote, "historical_control": REFERENCE_SHA})
    if promote:
        commit_json(a.out / "selected-policy.json", picked["model"])
    print(f"Selection complete; verified replacement: {promote}. Reports: {a.out}", flush=True)


if __name__ == "__main__":
    main()
