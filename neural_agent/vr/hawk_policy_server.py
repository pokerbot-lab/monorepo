"""Line-oriented TorchScript policy server for the Hawk smoke harness."""
import argparse
import base64
import json
import sys

import torch

from ..proto.lab_pb2 import Observation
from .fit import configure_device
from .observations import collate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    device = configure_device(a.device, 2)
    model = torch.jit.load(a.model, map_location=device).eval()
    for line in sys.stdin:
        try:
            job = json.loads(line)
            obs = [base64.b64decode(x, validate=True) for x in job["observations"]]
            x = collate(obs, device)
            with torch.inference_mode():
                probs = model(*x).float().cpu()
            out = {"id": job["id"], "rows": probs.tolist()}
        except Exception as exc:
            out = {"id": job.get("id") if "job" in locals() else None,
                   "error": f"{type(exc).__name__}: {exc}"[:400]}
        sys.stdout.write(json.dumps(out, separators=(",", ":")) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
