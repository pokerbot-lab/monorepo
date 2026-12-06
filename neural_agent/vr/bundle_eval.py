"""Private CPU inference subprocess for the native paired VR arena."""

import base64
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import sys

import torch

from ..proto.lab_pb2 import Observation
from .fit import configure_device
from .observations import collate
from .playground_export import export_discount


@torch.inference_mode()
def predict(model, records, device):
    if not 1 <= len(records) <= 256:
        raise ValueError("invalid bundle evaluation batch")
    groups = defaultdict(list)
    for i, raw in enumerate(records):
        length = len(Observation.FromString(raw).history) // 6
        if length > 512:
            raise ValueError("excessive evaluation history")
        groups[0 if length == 0 else max(4, 1 << (length - 1).bit_length())].append(i)
    out = [None] * len(records)
    for capacity, rows in groups.items():
        for start in range(0, len(rows), 32):
            part = rows[start:start + 32]
            pad = part + [part[-1]] * (32 - len(part))
            x = collate([records[i] for i in pad], device, history_capacity=capacity)
            p = model(*x)
            if p.shape != x[-1].shape or not torch.isfinite(p).all():
                raise ValueError("invalid bundle evaluation probabilities")
            for i, result in zip(part, p[:len(part)].tolist()):
                out[i] = result
    return out


def main():
    device = configure_device("cpu", int(sys.argv[1]))
    models = []
    for entry in json.loads(sys.stdin.readline()):
        data = Path(entry["path"]).read_bytes()
        if len(data) > 64 << 20 or hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError("paired arena bundle SHA mismatch")
        metadata = {"pokerlab.json": b""}
        model = torch.jit.load(io.BytesIO(data), map_location=device, _extra_files=metadata).eval()
        if metadata["pokerlab.json"].decode() != entry["model"]:
            raise ValueError("paired arena embedded identity mismatch")
        export_discount(json.loads(entry["model"]))
        models.append(model)
    if len(models) != 3:
        raise ValueError("paired arena requires three policies")
    for line in sys.stdin:
        request = json.loads(line)
        i = request["model"]
        if not 0 <= i < len(models):
            raise ValueError("invalid evaluation policy index")
        records = [base64.b64decode(raw, validate=True) for raw in request["observations"]]
        print(json.dumps(predict(models[i], records, device), allow_nan=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
