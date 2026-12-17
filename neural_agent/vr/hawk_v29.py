"""Isolated grid10 lineage. Prepare on CPU; run each training stage explicitly."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from .hawk_v25_gate import compare
from .hawk_v28 import train


RULES = "spin-gold-3max-4x-live-v1-grid10"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def freeze(directory, paths):
    directory.mkdir()
    with (directory / "SHA256SUMS").open("x") as manifest:
        for src in paths:
            dst = directory / src.name
            with src.open("rb") as inp, dst.open("xb") as out:
                shutil.copyfileobj(inp, out)
            dst.chmod(0o400)
            print(digest(src), "", dst.name, file=manifest)
    subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=directory, check=True)
    (directory / "SHA256SUMS").chmod(0o400)
    directory.chmod(0o500)


def checksum(path):
    with path.with_suffix(".sha256").open("x") as f:
        print(digest(path), "", path, file=f)


def prepare(root):
    src = root.parent / "v28/main-3"
    old = src.parent / "generation-2"
    subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=old, check=True)
    subprocess.run(["sha256sum", "-c", src/"Main3.sha256", src/"inputs.sha256"], check=True)
    gate = json.loads((src/"assessment/gate.json").read_text())
    if not gate["promote"] or gate.get("policy_sha256", digest(src/"Main3.pt")) != digest(src/"Main3.pt"):
        raise ValueError("Main3 not accepted or source digest mismatch")
    rules = json.loads((src/"rules.json").read_text())
    if rules != json.loads(Path("config/spin3x4-live.json").read_text()):
        raise ValueError("unexpected Main3 rules")
    rules.update(grid10=True, id=RULES)
    w = root/"main-3"
    w.mkdir()
    g = root/"generation-2"
    freeze(g, sorted(old.glob("*.pt")))
    (w/"rules.json").write_text(json.dumps(rules, indent=2))
    shutil.copyfile(src/"wta.json", w/"wta.json")
    for source, dest in ((src/"Main3.pt", "Main3.pt"), (g/"BR2.pt", "BR2-grid10.pt")):
        subprocess.run([sys.executable, "-B", "-m", "neural_agent.vr.hawk_grid10", source, w/dest], check=True)
        checksum(w/dest)
    (w/"migration.json").write_text(json.dumps(dict(source=str(src), source_sha256=digest(src/"Main3.pt"),
        policy_sha256=digest(w/"Main3.pt"), grid=10, trained_on_grid10=False), indent=2))


def response_for_main(w):
    folder = w/"br-3"
    report = json.loads((folder/"gate.json").read_text())
    scores = {}
    for mode, seed in (("three", 42000000), ("hu", 42100000)):
        rows = [json.loads((folder/f"BR{i}-{mode}.json").read_text()) for i in (2, 3)]
        sources = [w.parent/"generation-2/BR2.pt", folder/"round-3/train/model.pt"]
        for row, source in zip(rows, sources):
            if (row["rules_id"] != RULES or row["seed"] != seed or row["heads_up"] != (mode == "hu")
                    or [p["path"] for p in row["players"]] != [str(source), str(w/"Main3.pt"), str(w/"Main3.pt")]):
                raise ValueError("invalid BR3 arena")
        scores[mode] = compare(*rows)
    passed = all(s["ci95_pp"][0] > 0 for s in scores.values())
    if report["promote"] != passed or report["arenas"] != scores:
        raise ValueError("BR3 report mismatch")
    key = "new" if passed else "old"
    if scores["three"][key] <= 1/3+.01 and scores["hu"][key] <= .51:
        raise ValueError("BR edge <= 1 pp in both formats: review before Main4")
    return "BR3" if passed else "BR2"


def main(root, stage):
    if stage == "prepare":
        prepare(root)
        return
    w = root/"main-3"
    g = root/"generation-2"
    subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=g, check=True)
    subprocess.run(["sha256sum", "-c", w/"Main3.sha256", w/"BR2-grid10.sha256"], check=True)
    if stage == "br3":
        (w/"br-3").mkdir()
        train(w, "BR2", response=True, grid10=True)
    elif stage in ("main4", "main4-br4", "resume-main4-br4", "resume-packed"):
        resume = stage.startswith("resume-")
        direct = stage != "main4"
        br = "BR2" if direct else response_for_main(w)
        paths = sorted(g.glob("*.pt")) + [w/"Main3.pt"]
        if direct:
            paths.append(w/"BR2-grid10.pt")
        if br == "BR3":
            subprocess.run(["sha256sum", "-c", w/"BR3.sha256", w/"br-3/round-3/candidate.sha256"], check=True)
            if digest(w/"BR3.pt") != digest(w/"br-3/round-3/train/model.pt"):
                raise ValueError("BR3 is not the evaluated candidate")
            paths.append(w/"BR3.pt")
        dest = root/"main-4"
        if resume:
            archive = root/"generation-3"
            subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=archive, check=True)
            subprocess.run(["sha256sum", "-c", dest/"inputs.sha256", dest/"resume.sha256"], check=True)
            if stage == "resume-packed":
                subprocess.run(["sha256sum", "-c", dest/"packed.sha256"], check=True)
            if any(digest(p) != digest(archive/p.name) for p in paths):
                raise ValueError("resume population differs from frozen sources")
        else:
            freeze(root/"generation-3", paths)
        train(dest, br, grid10=True, resume=resume)
        if direct:
            if not json.loads((dest/"assessment/gate.json").read_text())["promote"]:
                print("Main4 rejected; BR4 skipped")
                return
            if digest(dest/"Main4.pt") != digest(dest/"round-3/train/model.pt"):
                raise ValueError("Main4 differs from evaluated candidate")
            (dest/"br-4").mkdir()
            train(dest, br, grid10=True, response=True, br4=True, resume=resume)
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
