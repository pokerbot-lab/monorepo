"""Compare successive Main policies in matched seats against the frozen population."""
import json
from pathlib import Path
import sys

from .hawk_v25_gate import compare


def opponents(generation):
    if generation not in (0, 1):
        raise ValueError("invalid parent generation")
    core = (f"Main{generation}", f"BR{generation}")
    archive = ("full97", "train40", "R2", "BR87", "R1")
    if generation:
        archive = ("Main0", "BR0") + archive
    return core, archive


def promote(results, generation=0):
    # Require clear improvements against both the parent and its exploiter.
    # Archive guard: no observed average loss or individually clear regression.
    current, history = opponents(generation)
    core = [results[f"{name}-{mode}"] for name in current for mode in ("three", "hu")]
    archive = [results[f"{name}-{mode}"] for name in history
               for mode in ("three", "hu")]
    return (all(x["ci95_pp"][0] > 0 for x in core)
            and sum(x["delta_pp"] for x in archive) >= 0
            and all(x["ci95_pp"][1] >= 0 for x in results.values()))


def main(directory, generation=0):
    results = {}
    seeds = set()
    current, history = opponents(generation)
    for opponent in (*current, *history, "mixed"):
        for mode in (("three",) if opponent == "mixed" else ("three", "hu")):
            key = f"{opponent}-{mode}"
            old, new = [json.loads((directory/f"{tag}-{key}.json").read_text())
                        for tag in ("parent", "student")]
            if old["seed"] in seeds or old["heads_up"] != (mode == "hu"):
                raise ValueError(f"invalid pairing: {key}")
            if generation and any(x["rules_id"] != "spin-gold-3max-4x-live-v1" for x in (old, new)):
                raise ValueError(f"wrong blind schedule: {key}")
            seeds.add(old["seed"])
            results[key] = compare(old, new)
    report = dict(promote=promote(results, generation), arenas=results)
    (directory/"gate.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
    return report["promote"]


if __name__ == "__main__":
    sys.exit(0 if main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv)>2 else 0) else 3)
