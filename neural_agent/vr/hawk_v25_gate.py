"""Champion gate: differences on matched tournament seed groups, in pp."""
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys


def compare(old, new, *, minimum=98304):
    for key in ("seed", "rotations", "tournaments", "heads_up", "equal_hu", "stack_pool", "hu_bank"):
        if old[key] != new[key]:
            raise ValueError(f"incompatible arenas: {key}")
    if [p["path"] for p in old["players"][1:]] != [p["path"] for p in new["players"][1:]]:
        raise ValueError("different opponents")
    r = old["rotations"]
    for d in (old, new):
        if (not d["paired"] or d["tournaments"] < max(16384, minimum) or len(d["group_wins"])*r != d["tournaments"]
                or sum(d["group_wins"]) != d["wins"] or sum(p["profit_chips"] for p in d["players"]) != 0):
            raise ValueError("invalid arena budget, rotations or chip balance")
    diffs = [100*(b-a)/r for a, b in zip(old["group_wins"], new["group_wins"], strict=True)]
    delta = mean(diffs)
    se = stdev(diffs) / math.sqrt(len(diffs))
    return dict(old=old["win_rate"], new=new["win_rate"], delta_pp=delta, se_pp=se,
                ci95_pp=[delta-1.96*se, delta+1.96*se])


def main():
    directory = Path(sys.argv[1])
    results = {}
    for mode in ("three", "hu", "equal", "inherited"):
        results[mode] = compare(*(json.loads((directory/f"{tag}-{mode}.json").read_text())
                                  for tag in ("leader", "candidate")))
    primary = [results["three"], results["hu"]]
    # The two primary modes use disjoint seeds. Require a positive lower
    # bound for their joint gain and no observed drop in either primary.
    lower = sum(x["delta_pp"] for x in primary) - 1.96*math.hypot(*(x["se_pp"] for x in primary))
    promote = (lower > 0 and all(x["delta_pp"] >= 0 for x in primary)
               and all(x["ci95_pp"][1] >= 0 for x in results.values()))
    report = dict(promote=promote, arenas=results)
    (directory/"gate.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
