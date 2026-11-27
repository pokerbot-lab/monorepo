"""Durable three-generation checks for full tournaments or settled 500-chip hands."""

import argparse
from contextlib import contextmanager
from pathlib import Path
import subprocess
import tempfile

from .full_cfr import commit_json, demand, read_json


@contextmanager
def logged_process(command, path):
    with path.open("x") as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as child:
            yield child, log


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--hand-chip", action="store_true", help="exercise the new Chip-EV default with five lines")
    p.add_argument("--interrupt", action="store_true", help="interrupt the G2 Advantage fit and verify optimizer recovery")
    p.add_argument("--out", type=Path, default=Path("runs"))
    args = p.parse_args()
    mode = "hand-chip" if args.hand_chip else "full-tournament"
    directory = Path(tempfile.mkdtemp(prefix=f"{mode}-smoke.", dir=args.out)).resolve()
    profile = directory / "rules.json"
    rules = (read_json(Path("config/spin3x4.json")) if args.hand_chip else
             {"id": "small-full-tournament-smoke-v1", "starting_stack": 5, "level_seconds": 9,
              "hand_overhead_seconds": 1, "action_seconds": 1, "levels": [[1, 2], [2, 4], [5, 10], [15, 15]]})
    commit_json(profile, rules)
    command = [str(args.binary.resolve()), "run", "--rules", str(profile), "--out", str(directory),
               "--iterations", "3", "--seed", "39751281", "--population-size", "5" if args.hand_chip else "2",
               "--population-fixed-lines", "--stable-advantage-inference",
               "--exact-blind-clock", "--population-average-policy", "--population-shadow-values",
               "--population-value-steps", "8", "--value-roots", "256", "--value-validation-roots", "16",
               "--roots", "128" if args.hand_chip else "64", "--strategy-roots", "384" if args.hand_chip else "256",
               "--eval-seeds", "8",
               "--width", "32", "--blocks", "1", "--steps", "64", "--train-batch", "64", "--reservoir", "10000",
               "--optimizer-checkpoint-every", "16", "--workers", "8" if args.hand_chip else "2", "--shard-size", "16",
               "--traverse-root-workers", "4", "--dataset-mib", "256",
               "--traverser", "process", "--device", "cpu", "--http", "", "--timeout", "5m"]
    if not args.hand_chip:
        command.append("--full-tournament-regret")
    commit_json(directory / "plan.json", {"command": command, "scope": f"{mode} smoke, not a strength benchmark"})
    print(directory, flush=True)
    training_log = directory / "training.log"
    if args.interrupt:
        checkpoint = "train p0002-learner-00-advantage-0002: optimizer checkpoint step 16 committed"
        with logged_process(command, training_log) as (child, log):
            for row in child.stdout:
                log.write(row)
                if checkpoint in row:
                    child.kill()  # This isolated smoke's own API only.
                    break
            demand(child.wait(timeout=20) == -9, "did not reach the planned interruption")
    else:
        with training_log.open("x") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=310, check=True)
    manifest, = directory.glob("run-*/manifest.json")
    run = manifest.parent.name
    with (directory / "resume.log").open("x") as log:
        subprocess.run([command[0], "run", "--resume", run, "--http", "", "--timeout", "3m"],
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=185)
    replay = directory / "replay.json"
    with replay.open("x") as report:
        subprocess.run([command[0], "audit-cohort-replay", "--run", run, "--through", "3"],
                       stdout=report, check=True, timeout=120)
    m = read_json(manifest)
    status = m["status"]
    receipt_key = "hand_chip_regret" if args.hand_chip else "full_tournament_regret"
    demand(status["stage"] == "complete" and len(status["models"]) == 3
           and m["options"][receipt_key] and m["options"]["population_replay"] == 2 and m["options"]["expire_regret_payloads"]
           and not (manifest.parent / "selected-policy.json").exists(),
           "wrong recipe, state or publication")
    previous = {}
    records = []
    for g, a in zip(status["models"], read_json(replay)["iterations"], strict=True):
        it = g["iteration"]
        demand(a["iteration"] == it and not g["population"]["champion"], "incorrect commit order or selection")
        for c, audited in zip(g["population"]["candidates"], a["members"], strict=True):
            member = c["member"]
            regret, strategy, value = member["dataset_stages"]
            stats = regret[receipt_key]
            demand(stats == audited[receipt_key] and ("regret_hand_bands" in regret) == args.hand_chip
                   and audited.get("retired_by_replay_window", False) == (it == 1)
                   and not regret.get("continuation_leaves") and not regret.get("parallel_rollouts")
                   and receipt_key not in strategy and receipt_key not in value,
                   "a cutoff or unrelated stage used the terminal recipe")
            if args.hand_chip:
                demand(stats["settled_leaves"] > 0 and "joint_regret_inference" in g["population"]
                       and len(c["policy_teachers"]) == it, "missing settlement or a Policy teacher iteration")
            heads = {"advantage": member["advantage"], "policy": member["policy"],
                     "value": member["shadow_value"]["checkpoint"]}
            line = member["lineage"]
            if args.interrupt and it == 2 and line == "line-00":
                demand(heads["advantage"]["resumed_from_step"] >= 16, "interrupted AdamW fit was restarted")
            old = previous.get(line, {})
            demand([r["generation"] for r in member["regret_replay"]] == list(range(max(1, it-1), it+1)),
                   "regret replay did not forget the expired generation")
            demand(heads["advantage"]["seen"] == sum(r["rows"] for r in member["regret_replay"]),
                   "Advantage received a different set of replay generations")
            for head, record in heads.items():
                demand(record.get("lineage_parent_id", "") == old.get(head, ""), "warm start used a different line or head")
            previous[line] = {k: v["model"]["id"] for k, v in heads.items()}
            records.append({"iteration": it, "lineage": line, "roots": regret["roots"], "nodes": regret["nodes"],
                            "replay_iterations": [r["generation"] for r in member["regret_replay"]],
                            "regret_rows": regret["examples"], receipt_key: stats,
                            "advantage_resumed_from_step": heads["advantage"].get("resumed_from_step", 0),
                            "unique_obs": audited.get("unique_observations_in_sample"),
                            "sample_obs": audited.get("ordered_observation_sample_rows")})
    if not args.hand_chip:
        demand(all(r[receipt_key]["max_label_hand"] > 1 for r in records), "did not emit later-hand labels")
    commit_json(directory / "receipt.json", {"run": run, "records": records})
    print(directory / "receipt.json", flush=True)


if __name__ == "__main__":
    main()
