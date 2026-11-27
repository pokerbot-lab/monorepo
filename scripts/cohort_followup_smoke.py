"""Three matched CPU arms for the Advantage/rollout fixes, with durable recovery."""

import argparse
from pathlib import Path
import tempfile

from .cohort_fixes_smoke import train, verify
from .full_cfr import commit_json, demand


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", required=True)
    p.add_argument("--out", type=Path, default=Path("runs"))
    args = p.parse_args()
    base = Path(tempfile.mkdtemp(prefix="cohort-followup-smoke.", dir=args.out))
    print(base, flush=True)
    arms = {}
    for name, stable, coupled in (("reference", False, False), ("stable", True, False), ("common-rng", True, True)):
        directory = base / name
        directory.mkdir()
        flags = ["--population-late-coverage", "--population-average-policy"]
        if stable:
            flags.append("--stable-advantage-inference")
        if coupled:
            flags.append("--common-rollout-rng")
        path = train(args.binary, directory, flags, coupled)
        arms[name] = verify(path, True, True, stable=stable, coupled=coupled, interrupted=coupled)
        print(name, arms[name]["run"], flush=True)

    # In the founder round no network plays regret roots. The modified RNG
    # must consume exactly the same number of continuation calls on the very
    # same expanded decisions; iteration 2 policies may legitimately differ.
    def founder_budget(arm):
        return [(r["lineage"], r["regret_rows"], r["cuts"], r["late"])
                for r in arm["records"] if r["iteration"] == 1]

    demand(founder_budget(arms["reference"]) == founder_budget(arms["stable"]) == founder_budget(arms["common-rng"]),
           "the fixes changed the founder traversal budget")
    commit_json(base / "receipt.json", {"protocol": "cohort-followup-smoke-v1", "arms": arms})
    print(base / "receipt.json", flush=True)


if __name__ == "__main__":
    main()
