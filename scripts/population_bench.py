"""Compare a completed population pilot against one learner at a matched core training budget."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

from scripts.full_cfr import RIVALS, commit_json, demand, read_json, selection_rank, summarize


REFERENCE = Path("runs/full-cfr-cuda-314159/through-32/run-3348745235/manifest.json")
REFERENCE_SHA = "d560202e91de86492e8fa2a8c0f1544b0d07e32c88dc1a0c91b211e253ced2b8"
SELECT_SEED, FINAL_SEED = 152022491, 178301917


def training_budget(history, opts):
    roots = {"regret": 0, "strategy": 0, "value": 0}
    fits = {"advantage": 0, "policy": 0, "value": 0}
    for generation in history:
        p = generation["population"]
        members = p["candidates"] + (p.get("births") or [])
        for item in members:
            m = item["member"]
            for stage in m["dataset_stages"]:
                roots[stage["kind"]] += stage["roots"]
            fits["advantage"] += bool(m.get("advantage"))
            fits["policy"] += bool(m.get("policy")) + bool(item.get("crossover_control"))
            fits["value"] += bool(m.get("shadow_value"))
    steps = {"advantage": fits["advantage"] * opts["Steps"],
             "policy": fits["policy"] * (opts.get("policy_steps") or opts["Steps"]),
             "value": fits["value"] * opts["Steps"]}
    return {"roots": roots, "optimizer_steps": steps,
            "baseline_regret_roots_per_generation": roots["regret"] // len(history),
            "baseline_strategy_roots_per_generation": roots["strategy"] // len(history),
            "baseline_advantage_steps_per_generation": steps["advantage"] // len(history),
            "baseline_policy_steps_per_generation": steps["policy"] // len(history)}


def audited_score(binary, worker, challenger, generation, control, control_gen, seed, blocks, dest):
    cm, bm = read_json(challenger), read_json(control)
    cmd = [binary, "audit-policy", "--student-only", "--manifest", str(challenger), "--generation", str(generation),
           "--control-manifest", str(control), "--control", str(control_gen), "--device", "cuda",
           "--python", worker, "--seed", str(seed), "--seeds", str(blocks), "--workers", "128", "--timeout", "12m"]
    for r in RIVALS:
        cmd += ["--opponent-manifest", r]
    env = dict(os.environ)
    env.pop("POKERLAB_POSTGRES_DSN", None)
    raw = read_json(dest) if dest.exists() else json.loads(subprocess.check_output(cmd, env=env, text=True, timeout=740))
    demand(raw["student_checkpoint"] == cm["status"]["models"][generation-1]["policy"]["model"]["id"] and
           raw["control_checkpoint"] == bm["status"]["models"][control_gen-1]["policy"]["model"]["id"], "wrong checkpoint")
    demand(raw["options"]["seed"] == seed and raw["device"].startswith("cuda"), "wrong arena device or seed")
    scores = raw["arms"][0]["results"] + [l["student_vs_control"] for l in raw["learned_policy_audit"]["lineups"]]
    demand(all(s["seed_blocks"] == blocks for s in scores), "wrong arena budget")
    if not dest.exists():
        commit_json(dest, raw)
    summary = summarize(scores)
    print(dest, summary, flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--population", required=True, type=Path)
    p.add_argument("--binary", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--python", default=".venv-cuda/bin/python")
    a = p.parse_args()
    m = read_json(a.population)
    opt, history = m["options"], m["status"]["models"]
    demand(m["status"]["stage"] == "complete" and opt["population_size"] == 5 and len(history) == 2 and
           opt["TrainBatch"] == 64, "compare requires the completed two-generation, five-agent pilot")
    demand(read_json(REFERENCE)["status"]["models"][1]["policy"]["model"]["id"] == REFERENCE_SHA, "reference changed")
    budget = training_budget(history, opt)
    for measure in ("regret_roots", "strategy_roots", "advantage_steps", "policy_steps"):
        kind, unit = measure.split("_")
        total = budget["roots" if unit == "roots" else "optimizer_steps"][kind]
        demand(budget[f"baseline_{measure}_per_generation"] * len(history) == total, f"budget cannot be matched: {measure}")
    a.out.mkdir(parents=True, exist_ok=True)
    plan = {"method": "population-vs-single-at-matched-core-budget-v1",
                "population": str(a.population), "reference": REFERENCE_SHA, "core_budget": budget,
                "note": "match regret roots, Strategy roots and optimizer updates, not wall time or inference rows; shadow Value does not affect training",
                "selection_seed": SELECT_SEED, "holdout_seed": FINAL_SEED, "holdout_blocks": 4096,
                "selection": "rank distinct published champions (generations 1 and 2) of both pipelines on the same fresh validation lineups"}
    plan_path = a.out / "plan.json"
    if plan_path.exists():
        demand(read_json(plan_path) == plan, "cannot continue a different comparison plan")
    else:
        demand(not any(a.out.iterdir()), "unexpected files in comparison directory")
        commit_json(plan_path, plan)
    binary = str(a.binary.resolve())
    cmd = [binary, "run", "--out", str(a.out / "single"), "--http", "", "--device", "cuda", "--python", a.python,
           "--rules", opt["Rules"], "--iterations", str(len(history)), "--seed", str(opt["Seed"]), "--train-batch", "64",
           "--roots", str(budget["baseline_regret_roots_per_generation"]), "--strategy-roots", str(budget["baseline_strategy_roots_per_generation"]),
           "--steps", str(budget["baseline_advantage_steps_per_generation"]), "--policy-steps", str(budget["baseline_policy_steps_per_generation"]),
           "--width", str(opt["Width"]), "--blocks", str(opt["Blocks"]), "--workers", str(opt["Workers"]),
           "--shard-size", str(opt["ShardSize"]), "--traverse-root-workers", str(opt["traverse_root_workers"]),
           "--traverse-rollout-workers", str(opt["traverse_rollout_workers"]), "--inference-batch", str(opt["InferenceBatch"]),
           "--reservoir", str(opt["Reservoir"]), "--eval-seeds", str(opt["EvalSeeds"]), "--teacher-gate-prior", "--teacher-gate-seeds", "128",
           "--optimizer-checkpoint-every", "64", "--api-restarts", "2", "--timeout", "45m"]
    for option, flag in (("policy_width", "policy-width"), ("policy_blocks", "policy-blocks"),
                         ("policy_learning_rate", "policy-learning-rate"), ("advantage_opening_quota", "advantage-opening-quota"),
                         ("advantage_opening_start", "advantage-opening-start")):
        if opt.get(option):
            cmd += ["--" + flag, str(opt[option])]
    manifests = list((a.out / "single").glob("run-*/manifest.json"))
    demand(len(manifests) <= 1, "ambiguous existing control runs")
    if manifests:
        s = read_json(manifests[0])["status"]
        if s["stage"] != "complete":
            with tempfile.NamedTemporaryFile(mode="w", prefix="single-resume-", suffix=".log", dir=a.out, delete=False) as f:
                print("Resuming", s["run"], "see", f.name, flush=True)
                subprocess.run([binary, "run", "--resume", s["run"], "--python", a.python, "--http", "",
                                "--api-restarts", "2", "--timeout", "45m"], check=True, stdout=f,
                               stderr=subprocess.STDOUT, timeout=2750)
    else:
        with (a.out / "single.log").open("x") as f:
            subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT, timeout=2750)
    single, = (a.out / "single").glob("run-*/manifest.json")
    sm = read_json(single)
    so = sm["options"]
    demand(sm["status"]["stage"] == "complete" and so["Iterations"] == len(history) and so["TrainBatch"] == 64 and
           so["Seed"] == opt["Seed"] and so["Roots"] == budget["baseline_regret_roots_per_generation"] and
           so["StrategyRoots"] == budget["baseline_strategy_roots_per_generation"] and
           so["Steps"] == budget["baseline_advantage_steps_per_generation"] and
           so["policy_steps"] == budget["baseline_policy_steps_per_generation"], "single learner did not finish the pinned budget")
    picked = {}
    for name, mpath in (("population", a.population), ("single", single)):
        seen, options = set(), []
        for g in read_json(mpath)["status"]["models"]:
            sha = g["policy"]["model"]["id"]
            if sha in seen:
                continue
            seen.add(sha)
            it = g["iteration"]
            summary = audited_score(binary, a.python, mpath, it, REFERENCE, 2, SELECT_SEED, 1024,
                                    a.out / f"selection-{name}-{it}.json")
            options.append({"generation": it, "checkpoint": sha, "metrics": summary})
        picked[name] = max(options, key=lambda x: selection_rank(x["metrics"]))
    selection = a.out / "selection.json"
    if selection.exists():
        demand(read_json(selection) == picked, "previous selection differs")
    else:
        commit_json(selection, picked)
    head_to_head = audited_score(binary, a.python, a.population, picked["population"]["generation"], single,
                                picked["single"]["generation"], FINAL_SEED, 4096, a.out / "holdout.json")
    report = a.out / "report.json"
    if not report.exists():
        commit_json(report, {"selected_before_holdout": picked, "population_vs_matched_single": head_to_head})


if __name__ == "__main__":
    main()
