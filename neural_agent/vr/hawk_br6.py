"""Grid10 BR6: fixed Main5 argmax, exploratory response, paired ablations."""
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

from .hawk_v29 import RULES, checksum, compare, digest


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2)


def prepare(root):
    main = root/"main-5"
    br = root/"main-4"
    subprocess.run(["sha256sum", "-c", main/"inputs.sha256", main/"round-3/candidate.sha256",
                    br/"BR5.sha256"], check=True)
    rules = json.loads((main/"rules.json").read_text())
    if rules["id"] != RULES or not rules["grid10"] or not json.loads((br/"br-5/gate.json").read_text())["promote"]:
        raise ValueError("expected Main5 Grid10 and accepted BR5")
    w = root/"br-6"
    w.mkdir()
    for name, source in (("BR5.pt", br/"BR5.pt"), ("Main5.pt", main/"round-3/train/model.pt"),
                         ("rules.json", main/"rules.json")):
        shutil.copyfile(source, w/name)
        if digest(source) != digest(w/name):
            raise ValueError(name)
        (w/name).chmod(0o400)
    for name in ("hawk-collect", "hawk-arena"):
        subprocess.run(["go", "build", "-o", w/name, "./cmd/"+name], check=True)
    files = sorted(w.iterdir())
    with (w/"inputs.sha256").open("x") as f:
        subprocess.run(["sha256sum", *files], check=True, stdout=f)


def quality(rows, expected, worlds):
    groups = {}
    for path in rows.glob("decisions-*.jsonl"):
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                val = row["ess"]
                if not 1-1e-7 <= val <= worlds+1e-7:
                    raise ValueError("invalid effective sample size")
                key = ("hu" if row["hu"] else "three") + str(row["street"])
                groups.setdefault(key, []).append(val)
    if sum(map(len, groups.values())) != expected:
        raise ValueError("wrong decision count")
    return {key: dict(n=len(v), median=statistics.median(v), below4=sum(x < 4 for x in v)/len(v))
            for key, v in sorted(groups.items())}


def assess(arena, old, new, target, smoke):
    scores = {}
    for mode, seed in (("three", 61000000), ("hu", 61100000)):
        for mask in (7, 6, 1, 0):
            pair = []
            for name, model in (("BR5", old), ("BR6", new)):
                row = arena(f"{name}-{mode}-mask{mask}", model, target, mode, seed, mask)
                if (row["argmax_mask"] != mask or row["rules_id"] != RULES or
                        row["heads_up"] != (mode == "hu") or row["seed"] != seed or
                        [p["path"] for p in row["players"]] != list(map(str, (model, target, target)))):
                    raise ValueError("arena configuration mismatch")
                pair.append(row)
            if smoke:
                continue
            score = compare(*pair)
            r = pair[1]["rotations"]
            groups = pair[1]["group_wins"]
            edge = 100*(score["new"]-1/r)
            margin = 196*statistics.stdev(groups)/math.sqrt(len(groups))/r
            score.update(edge_pp=edge, edge_ci95_pp=[edge-margin, edge+margin])
            scores[f"{mode}-mask{mask}"] = score
    if smoke:
        return {"smoke": True}
    # Predeclared primary comparison: both responses greedy vs greedy Main5.
    passed = all(scores[f"{mode}-mask7"]["ci95_pp"][0] > 0 for mode in ("three", "hu"))
    return dict(promote=passed, primary_mask=7, arenas=scores)


def train(w, out, smoke):
    if not os.environ.get("HAWK_POOL_SOCKET"):
        raise ValueError("use scripts/hawk-br6.sh")
    worlds, runouts, depth, roots = (4, 4, 2, 100) if smoke else (64, 48, 6, 80000)
    save(out/"config.json", dict(worlds=worlds, runouts=runouts, depth=depth, roots=roots,
                                 hero_greedy=.7, opponent="Main5-policy-argmax", smoke=smoke))
    common = ["--python", sys.executable, "--rules", w/"rules.json", "--workers", "16" if smoke else "512"]
    old, target = w/"BR5.pt", w/"Main5.pt"
    collect = [w/"hawk-collect", *common, "--br6", "--opponents", "v2", "--a2", target]
    checks = [w/"inputs.sha256"]

    def run(label, *cmd):
        print("===", label)
        with (out/f"{label}.log").open("x") as log:
            subprocess.run(cmd, check=True, stderr=log)

    def verify():
        subprocess.run(["sha256sum", "-c", *checks], check=True)

    verify()
    teacher = out/"teacher.jsonl"
    run("bootstrap", *collect, "--model", old, "--bootstrap-tours", "24" if smoke else "98304",
        "--seed", "306001", "--out", teacher)
    run("wta", sys.executable, "-B", "-m", "neural_agent.vr.hawk_wta_train",
        teacher, out/"table.json", "--net-out", out/"wta.json")
    checksum(out/"wta.json")
    checks.append(out/"wta.sha256")
    student = old
    for i in range(1, 2 if smoke else 4):
        folder = out/f"round-{i}"
        folder.mkdir()
        rows = folder/"rows"
        run(f"round-{i}/collect", *collect, "--model", student, "--price-lanes", "16" if smoke else "1344",
            "--decision-roots", str(roots), "--range-particles", str(worlds), "--runouts", str(runouts),
            "--river-depth", str(depth), "--wta-net", out/"wta.json", "--seed", str(306010+i), "--out", rows)
        save(folder/"ess.json", quality(rows, roots+roots//9, worlds))
        verify()
        run(f"round-{i}/fit", sys.executable, "-B", "-m", "neural_agent.vr.hawk_v25",
            student, folder/"train", "--rows", rows, "--roots", str(roots),
            "--steps", "2" if smoke else "2400", "--batch", "12" if smoke else "168",
            "--anchor-batch", "4" if smoke else "56", "--anchor", "0.01",
            "--device", "cpu" if smoke else "cuda", "--seed", str(306110+i))
        student = folder/"train/model.pt"
        checksum(student)
        checks.append(student.with_suffix(".sha256"))

    def arena(label, model, opponent, mode, seed, mask):
        path = out/f"{label}.json"
        run(label, w/"hawk-arena", *common, "--players", f"{model},{opponent},{opponent}",
            "--paired", "--tournaments", "6" if smoke else "98304", "--argmax-mask", str(mask),
            "--seed", str(seed), "--label", label, "--json", path, *(["--heads-up"] if mode == "hu" else []))
        return json.loads(path.read_text())

    report = assess(arena, old, student, target, smoke)
    verify()
    save(out/"gate.json", report)
    if report.get("promote"):
        from .hawk_v28 import publish
        publish(student, w/"BR6.pt")
    print(json.dumps(report))


if __name__ == "__main__":
    stage, root = sys.argv[1], Path(sys.argv[2]).resolve()
    if stage == "prepare":
        prepare(root)
    elif stage in ("smoke", "train"):
        train(root/"br-6", Path(sys.argv[3]).resolve(), stage == "smoke")
    else:
        raise ValueError(stage)
