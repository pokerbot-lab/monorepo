"""V28: train Main3 and optionally launch a separate BR3 against accepted Main3."""
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .hawk_population_gate import main as gate, opponents
from .hawk_v25_gate import compare


def accepted_response(src):
    root = src / "br-2"
    report = json.loads((root / "gate.json").read_text())
    scores = {}
    for mode in ("three", "hu"):
        rows = [json.loads((root / f"BR{i}-{mode}.json").read_text()) for i in (1, 2)]
        if any(row["rules_id"] != "spin-gold-3max-4x-live-v1"
               or row["heads_up"] != (mode == "hu")
               or any(p["path"] != str(src / "Main2.pt") for p in row["players"][1:])
               for row in rows):
            raise ValueError(f"invalid V27 target or rules: {mode}")
        scores[mode] = compare(*rows)
    passed = all(v["ci95_pp"][0] > 0 for v in scores.values())
    if report["promote"] is not passed or report["arenas"] != scores:
        raise ValueError("V27 gate does not match the four BR arenas")
    return "BR2" if passed else "BR1"


def train(w, br, *, response=False, grid10=False, br4=False, resume=False, wide_br5=False,
          restart_br5=False, final_round=False, main5=False):
    if final_round and not restart_br5:
        raise ValueError("final round restart requires BR5")
    if restart_br5 and not (wide_br5 and resume):
        raise ValueError("expected BR5 resume")
    if wide_br5 and not br4:
        raise ValueError("BR5 requires the Main4 target")
    if br4 and not (response and grid10):
        raise ValueError("BR4 requires a grid10 response run")
    generation = 3 if grid10 and (not response or br4) else 2
    if main5:
        if not grid10 or response or resume:
            raise ValueError("expected fresh Grid10 Main5")
        generation = 4
    allowed = ("BR2", "BR5") if main5 else (f"BR{generation-1}", f"BR{generation}")
    if not os.environ.get("HAWK_POOL_SOCKET") or br not in allowed:
        raise ValueError("expected shared daemon and accepted BR")
    if grid10:
        rules = json.loads((w / "rules.json").read_text())
        if not rules.get("grid10") or rules["id"] != "spin-gold-3max-4x-live-v1-grid10":
            raise ValueError("expected grid10 rules")
        if response and br != "BR2":
            raise ValueError("grid10 response starts from BR2")
    g = w.parent / f"generation-{generation}"
    number = generation + 1
    parent = w / f"Main{number}.pt" if response else g / f"Main{generation}.pt"
    if wide_br5:
        number = 5
    retain = br == "BR2" if main5 else br != f"BR{generation}"
    out = w / f"br-{number}" if response else w
    seed_base = (291000 if response else 290000) if grid10 else (281000 if response else 280000)
    if main5:
        seed_base = 293000
    if response:
        if (not grid10 or br4) and not json.loads((w / "assessment/gate.json").read_text())["promote"]:
            raise ValueError(f"{parent.stem} not accepted")
        subprocess.run(["sha256sum", "-c", parent.with_suffix(".sha256")], check=True)
        if br4:
            seed_base = 292000
    common = ["--python", sys.executable, "--rules", w / "rules.json", "--workers", "512"]
    population = ["--population", g, "--population-generation", str(generation), "--a2", parent]
    if response:
        population = ["--opponents", "v2", "--a2", parent]
    elif retain:
        population.append(f"--retain-{br.lower()}")

    def run(label, *args):
        print("===", datetime.now().astimezone().isoformat(timespec="seconds"), label)
        with open(out / f"{label}.log", "x") as log:
            subprocess.run(args, check=True, stderr=log)

    teacher = out / "teacher.jsonl"
    packed = os.environ.get("HAWK_POOL_PACKED") == "1"
    suffix = ("-packed" if packed else "-fast") if resume else ""
    collect = [w / f"hawk-collect{suffix}", *common, *population]
    arena_bin = w / ("hawk-arena-packed" if resume and packed else "hawk-arena")
    checks = [w / "inputs.sha256"]
    if resume:
        checks.append(w / ("packed.sha256" if packed else "resume.sha256"))
    student = g / f"{br}.pt" if response else parent
    if grid10 and response:
        student = (g if br4 else w) / "BR2-grid10.pt"
    if wide_br5:
        student = out / "initial.pt"
        checks.append(out / "initial.sha256")
        subprocess.run(["sha256sum", "-c", *checks], check=True)
    print("source", student, "target", parent)
    reuse = (resume and not response) or restart_br5
    if not reuse:
        run("bootstrap", *collect, "--model", student, "--bootstrap-tours", "98304",
            "--seed", str(seed_base+1), "--out", teacher)
        run("wta", sys.executable, "-B", "-m", "neural_agent.vr.hawk_wta_train",
            teacher, out / "table.json", "--net-out", out / "wta.json")
    first = 3 if final_round else 1
    if final_round:
        checks.extend(out/f"round-{i}/candidate.sha256" for i in (1, 2))
        subprocess.run(["sha256sum", "-c", *checks], check=True)
        student = out/"round-2/train/model.pt"
    for i in range(first, 4):
        folder = out / f"round-{i}"
        restart = reuse and i == first
        if not restart:
            folder.mkdir()
        rows = folder / ("rows"+suffix if restart else "rows")
        reduced = restart_br5 or main5
        extra = ["--price-lanes", "1344" if reduced else "1536"] if packed else []
        if restart:
            extra.extend(["--reuse-decisions", folder/("rows-fast" if packed and not restart_br5 else "rows")])
        run(f"round-{i}/collect" + (suffix if restart else ""), *collect, *extra,
            "--model", student, "--decision-roots", "80000",
            "--range-particles", "32", "--runouts", "24", "--river-depth", "6",
            "--wta-net", out / "wta.json", "--seed", str(seed_base+10+i), "--out", rows)
        if resume:
            subprocess.run(["sha256sum", "-c", *checks], check=True)
        run(f"round-{i}/fit", sys.executable, "-B", "-m", "neural_agent.vr.hawk_v25",
            student, folder / "train", "--rows", rows, "--roots", "80000",
            "--steps", "2400", "--batch", "168" if reduced else "192",
            "--anchor-batch", "56" if reduced else "64",
            "--anchor", "0.01", "--seed", str(seed_base+110+i))
        student = folder / "train/model.pt"
        with (folder / "candidate.sha256").open("x") as f:
            subprocess.run(["sha256sum", student], check=True, stdout=f)

    budget = 24576 if final_round else 98304

    def arena(label, model, a, b, mode, seed):
        run(label, arena_bin, *common, "--players",
            f"{model},{a},{b}", "--paired", "--tournaments", str(budget),
            "--seed", str(seed), "--label", Path(label).name, "--json", out / f"{label}.json",
            *(["--heads-up"] if mode == "hu" else []))

    if response:
        scores = {}
        base = 50000000 if br4 else (42000000 if grid10 else 41000000)
        for mode, seed in (("three", base), ("hu", base+100000)):
            rows = []
            for tag, model in ((br, g / f"{br}.pt"), (f"BR{number}", student)):
                label = f"{tag}-{mode}"
                arena(label, model, parent, parent, mode, seed)
                rows.append(json.loads((out / f"{label}.json").read_text()))
            scores[mode] = compare(*rows, minimum=budget)
        subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=g, check=True)
        subprocess.run(["sha256sum", "-c", *checks, parent.with_suffix(".sha256"),
                        out / "round-3/candidate.sha256"], check=True)
        passed = all(v["ci95_pp"][0] > 0 for v in scores.values())
        report = dict(promote=passed, arenas=scores, tournaments_per_arena=budget)
        with (out / "gate.json").open("x") as f:
            json.dump(report, f, indent=2)
        print(json.dumps(report))
        if passed:
            publish(student, w / f"BR{number}.pt")
        else:
            print(br, "retained")
        return

    assessment = w / "assessment"
    if main5:
        subprocess.run(["sha256sum", "-c", *checks, w/"round-3/candidate.sha256"], check=True)
        print("Main5 candidate ready for assessment")
        return
    assessment.mkdir()
    core, history = opponents(generation, retain)
    seed = 43000000 if grid10 else 38000000
    for name in (*core, *history, "mixed"):
        a, b = (g / f"{br}.pt", parent) if name == "mixed" else (g / f"{name}.pt",) * 2
        for mode in (("three",) if name == "mixed" else ("three", "hu")):
            seed += 100000
            for tag, model in (("parent", parent), ("student", student)):
                label = f"{tag}-{name}-{mode}"
                arena(f"assessment/{label}", model, a, b, mode, seed)
    subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=g, check=True)
    subprocess.run(["sha256sum", "-c", *checks, w / "round-3/candidate.sha256"], check=True)
    if gate(assessment, generation, retain):
        publish(student, w / f"Main{generation+1}.pt")
    else:
        print(parent.stem, "retained")


def publish(student, model):
    with student.open("rb") as src, model.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    model.chmod(0o400)
    with model.with_suffix(".sha256").open("x") as f:
        subprocess.run(["sha256sum", model], check=True, stdout=f)
    print(model.stem, "accepted")


if __name__ == "__main__":
    if sys.argv[3:] not in ([], ["--response"]):
        raise SystemExit("expected RUN BR [--response]")
    train(Path(sys.argv[1]), sys.argv[2], response=bool(sys.argv[3:]))
