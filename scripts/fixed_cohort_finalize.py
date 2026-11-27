"""Read-only finalization of the five-line, eight-iteration warm-up."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

from .full_cfr import commit_json, demand, read_json, summarize, wait_for_pilot


MILESTONES = (2, 4, 8)
LINEUPS = (
    "random 3-max",
    "push/fold + pressure 3-max",
    "tight HU",
    "population fixed cross-play 3-max",
)
HEADS = ("advantage", "policy", "value")


def describe_history(manifest):
    status, options = manifest["status"], manifest["options"]
    history = status["models"]
    demand(status["stage"] == "complete" and options["population_fixed_lines"]
           and options["Iterations"] == 8 and options["TrainBatch"] == 64
           and [g["iteration"] for g in history] == list(range(1, 9)), "incomplete/different experiment")
    lines = {f"line-{i:02d}": [] for i in range(5)}
    previous = {}
    for g in history:
        it, population = g["iteration"], g["population"]
        candidates = population["candidates"]
        demand(population["fixed_cohort"] and not any(population.get(k) for k in
               ("champion", "previous_elite", "births", "current_survivors"))
               and len(candidates) == 5 and g["continuation"] == "rollout"
               and not g.get("promoted"), "unexpected population selection or continuation")
        demand([c["member"]["lineage"] for c in candidates] == list(lines)
               and population["next_slots"] == [c["member"]["id"] for c in candidates], "cohort changed slots")
        for c in candidates:
            member = c["member"]
            line, replay = member["lineage"], member["regret_replay"]
            old = previous.get(line)
            count = min(2, it) if options.get("full_regret_max_hands") or options.get("hand_chip_regret") else it
            prior = old["regret_replay"] if old else []
            retained = prior[-(count-1):] if count > 1 else []
            demand(len(replay) == count and replay[:-1] == retained,
                   f"{line}: lost or changed prior replay")
            stages = member["dataset_stages"]
            heads = {"advantage": member["advantage"], "policy": member["policy"],
                     "value": member["shadow_value"]["checkpoint"]}
            old_ids = lines[line][-1]["head_sha256"] if old else {}
            demand(all(h["model"]["head"] == key and h.get("lineage_parent_id", "") == old_ids.get(key, "")
                       for key, h in heads.items()), f"{line}: mixed heads")
            rows = sum(r["rows"] for r in replay)
            demand(heads["advantage"]["seen"] == rows and replay[-1]["rows"] == stages[0]["examples"],
                   f"{line}: replay receipts disagree")
            measured = c.get("selection_scores")
            demand(bool(measured) == (it in MILESTONES), f"{line}: missing or extra arena")
            point = {
                "iteration": it,
                "head_sha256": {key: h["model"]["id"] for key, h in heads.items()},
                "regret_rows_scan": rows,
                "regret_rows_in_reservoir": heads["advantage"]["examples"],
                "strategy_rows": member["strategy_rows"],
                "shadow_value": member["shadow_value"]["validation"]["overall"],
            }
            if "full_tournament_regret" in stages[0]:
                point["full_tournament_regret"] = stages[0]["full_tournament_regret"]
            else:
                point["regret_hand_bands"] = stages[0]["regret_hand_bands"]
            if "hand_chip_regret" in stages[0]:
                point["hand_chip_regret"] = stages[0]["hand_chip_regret"]
            if measured:
                point["paired_vs_own_iteration_1"] = summarize(measured, LINEUPS)
                point["scores"] = measured
            lines[line].append(point)
            previous[line] = member
    milestones = {}
    for it in MILESTONES:
        summaries = [p[it - 1]["paired_vs_own_iteration_1"] for p in lines.values()]
        milestones[it] = {
            "median_line_delta_pp": statistics.median(s["mean_delta_pp"] for s in summaries),
            "positive_point_estimates": sum(s["mean_delta_pp"] > 0 for s in summaries),
            "positive_lower_bounds": sum(s["mean_delta_ci95_pp"][0] > 0 for s in summaries),
        }
    return lines, milestones


def completed_training_source(directory):
    try:
        exit_receipt = read_json(directory / "training-exit.json")
    except FileNotFoundError:
        # The API writes its terminal manifest before exiting. The launcher
        # publishes its own receipt afterwards, which can race the pidfd.
        # The full manifest and (in the audit) committed ledger still have
        # to validate; an interrupted run cannot pass as complete.
        pass
    else:
        demand(exit_receipt["exit_code"] == 0, "training did not finish successfully; not starting CUDA audit")
    manifest, = directory.glob("run-*/manifest.json")
    demand(not (manifest.parent / "selected-policy.json").exists(), "unexpected selection in warm-up")
    source = read_json(manifest)
    lines, milestones = describe_history(source)
    return manifest, source, lines, milestones


def finalize(directory, binary, *, resume_audit=False):
    directory, binary = directory.resolve(), binary.resolve()
    training = read_json(directory / "plan.json")
    probe = training["stability_probe"]
    demand(training["protocol"] == "fixed-five-triples-warmup-v1" and training["no_selection"]
           and tuple(training["policy_milestones"]) == MILESTONES, "wrong training plan")
    launch = read_json(directory / "launch.json")
    out = directory / "final-audit"
    options = {
        "seed": probe["seed"], "roots": probe["roots"], "reference_rollouts": probe["reference_rollouts"],
        "min_reference_gap": .125, "workers": 256, "timeout": "40m",
        "binary": str(binary), "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "training_plan_sha256": hashlib.sha256((directory / "plan.json").read_bytes()).hexdigest(),
    }
    if resume_audit:
        demand(read_json(out / "plan.json") == options and set(p.name for p in out.iterdir()) == {"plan.json"},
               "can only resume an audit that has not started, with the original pinned plan")
    else:
        out.mkdir()
        commit_json(out / "plan.json", options)
    wait_for_pilot(launch["pid"], str(directory), timeout_seconds=8 * 60 * 60 + 120)
    manifest, source, lines, milestones = completed_training_source(directory)
    # Preserve the complete arena and replay summary even if the stability
    # subprocess fails later (e.g. unavailable GPU).
    results = {"source_run": source["status"]["run"], "manifest": str(manifest), "lines": lines,
               "milestones": milestones, "no_selection": True}
    commit_json(out / "training-summary.json", results)
    demand(hashlib.sha256(binary.read_bytes()).hexdigest() == options["binary_sha256"],
           "audit binary changed after scheduling")
    args = [str(binary), "audit-cohort-stability", "--manifest", str(manifest), "--out", str(out),
            "--device", "cuda", "--python", ".venv-cuda/bin/python", "--seed", str(options["seed"]),
            "--probe-roots", str(options["roots"]), "--reference-rollouts", str(options["reference_rollouts"]),
            "--min-reference-gap", str(options["min_reference_gap"]), "--workers", str(options["workers"]),
            "--timeout", options["timeout"]]
    with (out / "stability.log").open("x") as log:
        proc = subprocess.run(args, stdout=subprocess.PIPE, stderr=log, check=True, text=True)
    stability = json.loads(proc.stdout)
    demand(stability["source_run"] == results["source_run"]
           and stability["sha256_verified_checkpoints_by_head"] == dict.fromkeys(HEADS, 40)
           and tuple(point["iteration"] for point in stability["points"]) == MILESTONES, "audit is incomplete")
    for point in stability["points"]:
        it = point["iteration"]
        demand(point["advantage_models_by_line"] == [p[it - 1]["head_sha256"]["advantage"] for p in lines.values()],
               "audit used different Advantage versions")
    results["stability"] = stability
    commit_json(out / "report.json", results)
    print(out / "report.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("bin/pokerlab-cohort-stability"))
    parser.add_argument("--resume-audit", action="store_true", help="reuse a pinned plan that has not started")
    args = parser.parse_args()
    finalize(args.directory, args.binary, resume_audit=args.resume_audit)


if __name__ == "__main__":
    main()
