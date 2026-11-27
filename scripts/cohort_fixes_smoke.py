"""CPU smoke over the real PostgreSQL/MinIO and local gRPC workers."""

import argparse
from pathlib import Path
import subprocess
import tempfile

from .full_cfr import commit_json, demand, read_json


COMMON = [
    "--iterations", "2", "--population-size", "2", "--population-fixed-lines", "--full-tournament-regret=false",
    "--exact-blind-clock", "--population-replay", "2", "--population-shadow-values",
    "--population-value-steps", "8", "--value-roots", "64", "--value-validation-roots", "16",
    "--seed", "39751281", "--roots", "128", "--strategy-roots", "384", "--eval-seeds", "8",
    "--width", "32", "--blocks", "1", "--steps", "64", "--train-batch", "64", "--reservoir", "10000",
    "--optimizer-checkpoint-every", "16", "--workers", "2", "--shard-size", "32",
    "--traverse-root-workers", "8", "--traverse-rollout-workers", "4",
    "--traverser", "process", "--device", "cpu", "--http", "", "--timeout", "5m",
]


def train(binary, directory, flags, interrupt):
    cmd = [binary, "run", "--out", str(directory), *COMMON, *flags]
    with (directory / "train.log").open("x") as log:
        if interrupt:
            cutoff = "train p0002-learner-00-advantage-0002: optimizer checkpoint step 16 committed"
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, bufsize=1) as child:
                for line in child.stdout:
                    log.write(line)
                    if cutoff in line:
                        child.kill()  # The canary just spawned by this function.
                        break
                demand(child.wait(timeout=20) == -9, "did not hit the canary interruption")
        else:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=305)
    path, = directory.glob("run-*/manifest.json")
    if interrupt:
        with (directory / "resume.log").open("x") as log:
            subprocess.run([binary, "run", "--resume", path.parent.name, "--http", "", "--timeout", "3m"],
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=185)
    with (directory / "replay.json").open("x") as output:
        subprocess.run([binary, "audit-cohort-replay", "--run", path.parent.name, "--through", "2"],
                       stdout=output, check=True, timeout=185)
    return path


def verify(path, coverage, averaged, *, stable=False, coupled=False, interrupted=None):
    if interrupted is None:
        interrupted = averaged  # Original smoke only interrupts the combined arm.
    m = read_json(path)
    status = m["status"]
    demand(status["stage"] == "complete" and len(status["models"]) == 2
           and m["schema"] == "obs-v2:grid-v1" and m["value_schema"] == "boundary-v1"
           and not (path.parent / "selected-policy.json").exists(), "wrong schema, state or publication")
    demand(m["options"].get("stable_advantage_inference", False) == stable
           and m["options"].get("common_rollout_rng", False) == coupled, "run resumed with the wrong recipe")
    results = []
    previous = {}
    for it, g in enumerate(status["models"], 1):
        demand(g["continuation"] == "rollout" and not g["population"]["champion"] and not g.get("policy"),
               "unexpected promotion or teacher continuation")
        for i, c in enumerate(g["population"]["candidates"]):
            member = c["member"]
            heads = {"advantage": member["advantage"], "policy": member["policy"],
                     "value": member["shadow_value"]["checkpoint"]}
            old = previous.get(i)
            demand(not member.get("active_label_teacher") and len(member["regret_replay"]) == it
                   and member["regret_replay"][:-1] == (old["replay"] if old else []), "changed lineage replay")
            ids = {name: record["model"]["id"] for name, record in heads.items()}
            for name, record in heads.items():
                demand(record["model"].get("exact_blind_clock", False) == (name != "value")
                       and record["model"].get("stable_advantage_inference", False) == (stable and name == "advantage")
                       and record.get("lineage_parent_id", "") == (old["heads"][name] if old else ""),
                       "unexpected input schema or head from another lineage")
            expected = [{"id": ids["advantage"], "weight": 1}]
            if averaged and old:
                expected = [{"id": old["heads"]["advantage"], "weight": 1}, {"id": ids["advantage"], "weight": 2}]
            demand(c["policy_teachers"] == expected, "policy used wrong snapshots")
            regret, strategy, value = member["dataset_stages"]
            late = regret.get("late_regret_coverage")
            demand(regret.get("common_rollout_rng", False) == coupled
                   and not strategy.get("common_rollout_rng") and not value.get("common_rollout_rng"),
                   "RNG recipe did not stay scoped to regret rollouts")
            demand((late is not None) == coverage, "clock-only control changed its regret recipe")
            if coverage:
                demand(late["attempted_3max_hu"] == [16, 16] and min(late["examples_3max_hu"]) > 0,
                       "missing late 3-max or HU data")
            if interrupted and old and i == 0:
                demand(heads["advantage"]["resumed_from_step"] >= 16, "did not resume the interrupted AdamW fit")
            previous[i] = {"heads": ids, "replay": member["regret_replay"]}
            results.append({"iteration": it, "lineage": member["lineage"],
                            "teachers": [t["weight"] for t in expected], "late": late,
                            "regret_rows": regret["examples"], "cuts": regret["continuation_leaves"]})
    return {"run": path.parent.name, "records": results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", default="bin/pokerlab-cohort-fixes")
    p.add_argument("--out", type=Path, default=Path("runs"))
    args = p.parse_args()
    base = Path(tempfile.mkdtemp(prefix="cohort-fixes-smoke.", dir=args.out))
    print(base, flush=True)
    result = {}
    for name, coverage, averaged in [("control", False, False), ("coverage", True, False), ("combined", True, True)]:
        directory = base / name
        directory.mkdir()
        flags = ["--population-late-coverage"] if coverage else []
        if averaged:
            flags.append("--population-average-policy")
        result[name] = verify(train(args.binary, directory, flags, averaged), coverage, averaged)
        print(name, result[name]["run"], flush=True)
    commit_json(base / "receipt.json", result)
    print(base / "receipt.json", flush=True)


if __name__ == "__main__":
    main()
