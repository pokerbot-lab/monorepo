"""Resume complete rotation groups. Only report strength after both arenas finish."""
import json
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys


def summarize(groups, rotations):
    if len(groups) * rotations != 98304 or any(not 0 <= x <= rotations for x in groups):
        raise ValueError("incomplete paired arena")
    rate = mean(groups) / rotations
    margin = 1.96 * stdev(groups) / rotations / len(groups)**0.5
    return dict(tournaments=98304, wins=sum(groups), win_rate=rate,
                neutral=1 / rotations, ci95=[rate - margin, rate + margin])


def run(out):
    model = out.parent / "Main1.pt"
    groups = {"three": [], "hu": []}
    counters = {mode: {} for mode in groups}
    for i in range(32):
        for mode, rotation in (("three", 3), ("hu", 2)):
            seed = 270000 + 2 * i + (mode == "hu")
            label = f"{mode}-{i:02d}"
            target = out / f"{label}.json"
            part = target.with_suffix(".part")
            if not target.exists():
                print("starting", label, flush=True)
                cmd = [str(out / "hawk-arena"), "--python", sys.executable,
                       "--rules", "config/spin3x4-live.json",
                       "--challenger", str(model), "--opponent", str(model),
                       "--names", "Main1+RTS,Main1,Main1", "--label", label,
                       "--rts-wta", str(out.parent / "wta.json"), "--paired",
                       "--workers", "512", "--tournaments", "3072", "--seed", str(seed),
                       "--json", str(part)]
                if mode == "hu":
                    cmd.append("--heads-up")
                with target.with_suffix(".log").open("w") as log:
                    subprocess.run(cmd, stdout=log, stderr=log, check=True)
            data = json.loads((target if target.exists() else part).read_text())
            rows = data["group_wins"]
            stats = data["rollout_wta"]
            if not (data["paired"] and data["seed"] == seed and data["rotations"] == rotation
                    and data["rules_id"] == "spin-gold-3max-4x-live-v1"
                    and data["tournaments"] == len(rows) * rotation == 3072
                    and data["wins"] == sum(rows) and stats["completed"] > 0
                    and stats["worlds"] == 32 and stats["runouts"] == 24):
                raise ValueError(f"invalid shard {label}")
            if not target.exists():
                os.replace(part, target)
            groups[mode].extend(rows)
            for key, value in stats.items():
                if key not in ("worlds", "runouts"):
                    counters[mode][key] = counters[mode].get(key, 0) + value
    result = {mode: dict(summarize(groups[mode], n), search=counters[mode])
              for mode, n in (("three", 3), ("hu", 2))}
    tmp = out / "report.part"
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(out / "report.json")
    print(json.dumps(result))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
