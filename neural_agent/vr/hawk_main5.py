"""Freeze the V29 population after the paired short BR5 assessment."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

from .hawk_population_gate import opponents
from .hawk_v29 import RULES, compare, digest, freeze, train


def prepare(root):
    w = root/"main-5"
    w.mkdir(mode=0o700)
    shutil.copyfile(root/"main-4/rules.json", w/"rules.json")
    files = [w/"rules.json"]
    for name in ("hawk-collect", "hawk-arena"):
        path = w/name
        subprocess.run(["go", "build", "-o", path, "./cmd/"+name], check=True)
        files.append(path)
    with (w/"inputs.sha256").open("x") as f:
        subprocess.run(["sha256sum", *files], stdout=f, check=True)


def select(root):
    src = root/"main-4"
    b = src/"br-5"
    scores = {}
    for mode, seed in (("three", 50000000), ("hu", 50100000)):
        rows = []
        for tag, model in (("BR2", root/"generation-3/BR2.pt"),
                           ("BR5", b/"round-3/train/model.pt")):
            row = json.loads((b/f"{tag}-{mode}.json").read_text())
            if (row["seed"] != seed or row["rules_id"] != RULES or
                    row["heads_up"] != (mode == "hu") or row["tournaments"] != 24576 or
                    [p["path"] for p in row["players"]] != [str(model)] + [str(src/"Main4.pt")]*2):
                raise ValueError(f"wrong assessment: {tag}-{mode}")
            rows.append(row)
        scores[mode] = compare(*rows, minimum=24576)
    passed = all(x["ci95_pp"][0] > 0 for x in scores.values())
    report = json.loads((b/"gate.json").read_text())
    if report["promote"] is not passed or report["arenas"] != scores:
        raise ValueError("BR5 assessment mismatch")
    if passed and digest(src/"BR5.pt") != digest(b/"round-3/train/model.pt"):
        raise ValueError("wrong BR5 weights")
    return "BR5" if passed else "BR2"


def main(root):
    w, src, old = root/"main-5", root/"main-4", root/"generation-3"
    subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=old, check=True)
    subprocess.run(["sha256sum", "-c", w/"inputs.sha256", src/"Main4.sha256",
                    src/"br-5/round-3/candidate.sha256"], check=True)
    br = select(root)
    core, archive = opponents(4, br == "BR2")
    paths = [(src if name in ("Main4", "BR5") else old)/f"{name}.pt"
             for name in (*core, *archive)]
    freeze(root/"generation-4", paths)
    print("Main5 population:", *core, *archive)
    train(w, br, grid10=True, main5=True)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    if sys.argv[2:] == ["prepare"]:
        prepare(root)
    elif sys.argv[2:] == ["start"]:
        if not (root/"main-5").exists():
            prepare(root)
        main(root)
    elif not sys.argv[2:]:
        print("BR5 assessment finished; Main5 deferred for architecture review")
    else:
        raise SystemExit("expected prepare or start")
