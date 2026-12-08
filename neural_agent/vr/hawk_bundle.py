"""Package a Hawk V2 TorchScript policy as a Playground Pi bundle."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--run", default="vr-hawk-v2")
    p.add_argument("--iteration", type=int, default=10)
    p.add_argument("--rules", type=Path, default=Path("config/spin3x4-vr.json"))
    a = p.parse_args()
    rules = json.loads(a.rules.read_bytes())
    model = torch.jit.load(str(a.model), map_location="cpu").eval()
    meta = dict(bundle="pokerlab-vr-pi-v1", head="vr-pi", run=a.run,
                iteration=a.iteration, policy_iteration=a.iteration + 1,
                offset=0, teachers=[1, 2, 3], observation="obs-v2:grid-v1",
                output="masked-probabilities:f32[B,6]", rules=rules)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=a.out.parent, prefix=".hawk-bundle-") as tmp:
        stage = Path(tmp)
        model_path = stage / "model.pt"
        body = json.dumps(meta, indent=2, allow_nan=False)
        torch.jit.save(model, str(model_path), _extra_files={"pokerlab.json": body})
        wrapper = b'{"model":' + body.encode() + b',"sha256":"' + sha(model_path).encode() + b'","bytes":' + str(model_path.stat().st_size).encode() + b'}\n'
        (stage / "manifest.json").write_bytes(wrapper)
        if a.out.exists():
            raise SystemExit(f"output exists: {a.out}")
        stage.rename(a.out)
    print(a.out)


if __name__ == "__main__":
    main()
