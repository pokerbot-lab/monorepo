"""Verify tensors and frozen data from an audit-policy-scale report."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(report):
    require(report["protocol"] == "frozen-policy-scale-v1", "not a frozen Policy scale report")
    for row in report["strategy_shards"]:
        path = Path(row["local_path"])
        require(path.stat().st_size == row["bytes"] and digest(path) == row["sha256"],
                f"Strategy digest or size mismatch: {path}")
    result = []
    for name in ("control", "target"):
        arm = report[name]
        a, m = arm["architecture"], arm["trained"]["model"]
        path = Path(m["path"])
        require(digest(path) == m["id"], f"checkpoint digest mismatch: {path}")
        data = torch.load(path, map_location="cpu", weights_only=True)
        params = sum(t.numel() for t in data["weights"].values())
        require((data["head"], data["width"], data["blocks"], params) ==
                ("policy", a["width"], a["layers"], a["expected_parameters"]),
                f"unexpected Policy tensor layout: {path}")
        result.append(dict(arm=name, width=data["width"], blocks=data["blocks"],
                           actual_parameter_count=params, sha256=m["id"]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.report.read_text())), indent=2))
