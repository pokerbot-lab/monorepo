"""Compare successive Main policies in matched seats against the frozen population."""
import json
from pathlib import Path
import sys

from .hawk_v25_gate import compare


def opponents(generation, retain_previous=False):
    if generation == 4:
        _, archive = opponents(3, True)
        return ("Main4", "BR2" if retain_previous else "BR5"), (
            ("Main3",) if retain_previous else ("Main3", "BR2")) + archive
    if generation == 3:
        _, archive = opponents(2)
        return ("Main3", "BR2" if retain_previous else "BR3"), (
            ("Main2",) if retain_previous else ("Main2", "BR2")) + archive
    if generation not in (0, 1, 2) or (retain_previous and generation != 2):
        raise ValueError("invalid parent generation")
    core = (f"Main{generation}", "BR1" if retain_previous else f"BR{generation}")
    archive = ("full97", "train40", "R2", "BR87", "R1")
    if generation:
        archive = ("Main0", "BR0") + archive
    if generation == 2:
        archive = (("Main1",) if retain_previous else ("Main1", "BR1")) + archive
    return core, archive


def promote(results, generation=0, retain_previous=False):
    # Require clear improvements against both the parent and its exploiter.
    # Archive guard: no observed average loss or individually clear regression.
    current, history = opponents(generation, retain_previous)
    core = [results[f"{name}-{mode}"] for name in current for mode in ("three", "hu")]
    archive = [results[f"{name}-{mode}"] for name in history
               for mode in ("three", "hu")]
    return (all(x["ci95_pp"][0] > 0 for x in core)
            and sum(x["delta_pp"] for x in archive) >= 0
            and all(x["ci95_pp"][1] >= 0 for x in results.values()))


def main(directory, generation=0, retain_previous=False):
    results = {}
    seeds = set()
    current, history = opponents(generation, retain_previous)
    for opponent in (*current, *history, "mixed"):
        for mode in (("three",) if opponent == "mixed" else ("three", "hu")):
            key = f"{opponent}-{mode}"
            old, new = [json.loads((directory/f"{tag}-{key}.json").read_text())
                        for tag in ("parent", "student")]
            if old["seed"] in seeds or old["heads_up"] != (mode == "hu"):
                raise ValueError(f"invalid pairing: {key}")
            expected = "spin-gold-3max-4x-live-v1" + ("-grid10" if generation >= 3 else "")
            if generation and any(x["rules_id"] != expected for x in (old, new)):
                raise ValueError(f"wrong blind schedule: {key}")
            seeds.add(old["seed"])
            results[key] = compare(old, new)
    report = dict(promote=promote(results, generation, retain_previous), arenas=results)
    (directory/"gate.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
    return report["promote"]


if __name__ == "__main__":
    sys.exit(0 if main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv)>2 else 0) else 3)
