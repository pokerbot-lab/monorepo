"""Four-generation Chip EV canary: two heads, optimizer recovery and retention."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import tempfile
from urllib.parse import quote

from .full_cfr import commit_json, demand, read_json


@contextmanager
def logged_process(command, path):
    with path.open("x") as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as child:
            yield child, log


def object_status(ref):
    demand(ref.startswith("s3://"), "expected managed artifact")
    base = os.environ["POKERLAB_S3_ENDPOINT"].rstrip("/")
    auth = os.environ["POKERLAB_S3_ACCESS_KEY"] + ":" + os.environ["POKERLAB_S3_SECRET_KEY"]
    return int(subprocess.check_output(
        ["curl", "--silent", "--show-error", "--max-time", "10", "--aws-sigv4", "aws:amz:us-east-1:s3",
         "--user", auth, "--head", "-o", "/dev/null", "-w", "%{http_code}", base + "/" + quote(ref[5:])],
        text=True))


def train_canary(a):
    a.out.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="chip-ev-smoke.", dir=a.out)).resolve()
    cmd = [str(a.binary.absolute()), "run", "--out", str(directory),
           "--seed", "16596422108241753306", "--iterations", "4", "--rules", "config/spin3x4.json",
           "--roots", str(a.roots), "--strategy-roots", str(a.strategy_roots),
           "--width", str(a.width), "--blocks", str(a.blocks),
           "--steps", str(a.steps), "--optimizer-checkpoint-every", str(a.steps // 2),
           "--monitor-sample-roots", "0",
           "--workers", "12", "--shard-size", "32", "--dataset-mib", "768", "--device", a.device,
           "--python", str(Path(a.python).absolute()), "--http", "", "--timeout", "7m"]
    commit_json(directory / "plan.json", {"command": cmd, "scope": "short recovery and storage canary; not a strength run"})
    print(directory, flush=True)
    marker = f"train p0002-learner-00-advantage-0002: optimizer checkpoint step {a.steps // 2} committed"
    with logged_process(cmd, directory / "training.log") as (child, log):
        for row in child.stdout:
            log.write(row)
            if marker in row:
                child.kill()
                break
        demand(child.wait(timeout=20) == -9, "did not interrupt the planned fit")
    manifest, = directory.glob("run-*/manifest.json")
    run = manifest.parent.name
    with (directory / "resume.log").open("x") as log:
        subprocess.run([cmd[0], "run", "--resume", run, "--http", "", "--timeout", "7m"], stdout=log,
                       stderr=subprocess.STDOUT, timeout=425, check=True)
    return directory


def verify_canary(binary, directory):
    manifest, = directory.glob("run-*/manifest.json")
    run = manifest.parent.name
    replay = subprocess.run([binary, "audit-cohort-replay", "--run", run, "--through", "4"],
                            capture_output=True, text=True, timeout=90)
    demand(replay.returncode == 0, "replay audit failed: " + replay.stderr.strip())
    replay_path = directory / "verified-replay.json"
    replay_data = json.loads(replay.stdout)
    if replay_path.exists():
        demand(read_json(replay_path) == replay_data, "repeat replay audit changed")
    else:
        commit_json(replay_path, replay_data)
    m = read_json(manifest)
    o, st = m["options"], m["status"]
    demand(st["stage"] == "complete" and len(st["models"]) == 4 and o["matched_hand_leaf"] == "chip",
           "incorrect Chip EV run")
    stats = Counter()
    out = []
    for g in st["models"]:
        it = g["iteration"]
        demand(g["continuation"] == "chip", "wrong payoff marker")
        for c in g["population"]["candidates"]:
            member = c["member"]
            demand("shadow_value" not in member, "obsolete network in generation receipt")
            regret, strategy = member["dataset_stages"]
            x = regret["matched_hand_regret"]
            rev = member["regret_replay"]
            demand(x["leaf"] == "chip" and x["settled_leaves"] > 0 and x["chip_leaves"] == x["settled_leaves"]
                   and not regret.get("continuation_leaves"), "wrong Chip EV payoff path")
            demand([s["generation"] for s in rev] == list(range(max(1, it-1), it+1))
                   and [teacher["weight"] for teacher in c["policy_teachers"]] == list(range(max(1, it-2), it+1))
                   and member["advantage"]["seen"] == sum(s["rows"] for s in rev),
                   "wrong regret/teacher windows or row count")
            resumed = member["advantage"].get("resumed_from_step", 0)
            if it == 2 and member["lineage"] == "line-00":
                demand(resumed == o["optimizer_checkpoint_every"], "the chosen fit did not resume from its snapshot")
            for checkpoint in (member["advantage"], member["policy"]):
                status = object_status(checkpoint["model"]["path"])
                demand(status == (404 if it == 1 else 200), "wrong weight retention")
                stats["weights_retired" if status == 404 else "weights_live"] += 1
            for ref in rev[-1]["shards"]:
                status = object_status(ref)
                demand(status == (404 if it < 3 else 200), "wrong regret retention")
                stats["regret_retired" if status == 404 else "regret_live"] += 1
            for ref in member["strategy_shards"]:
                demand(object_status(ref) == 404, "committed non-replay data was not removed")
                stats["non_replay_retired"] += 1
            demand(not strategy.get("continuation_leaves"), "unexpected Strategy continuation")
            out.append({"iteration": it, "lineage": member["lineage"], "leaf": x, "advantage_resume_step": resumed})
    demand(stats["weights_retired"] == 10 and stats["weights_live"] == 30, "incorrect final model count")
    with (directory / "restore-complete.log").open("x") as log:
        subprocess.run([binary, "run", "--resume", run, "--http", "", "--timeout", "2m"], stdout=log,
                       stderr=subprocess.STDOUT, timeout=125, check=True)
    commit_json(directory / "receipt.json", {"run": run, "objects": dict(stats), "records": out})
    print(directory / "receipt.json", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--python", default=".venv-cuda/bin/python")
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--blocks", type=int, default=5)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--roots", type=int, default=128)
    p.add_argument("--strategy-roots", type=int, default=256)
    p.add_argument("--verify-directory", type=Path, help="audit an already completed canary without fitting again")
    a = p.parse_args()
    demand(a.steps >= 4 and a.steps % 2 == 0, "steps must be positive, even and at least four")
    directory = a.verify_directory.resolve() if a.verify_directory else train_canary(a)
    verify_canary(str(a.binary.absolute()), directory)


if __name__ == "__main__":
    main()
