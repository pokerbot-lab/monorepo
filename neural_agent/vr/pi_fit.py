"""Offline, single-teacher Π fit from sealed local copies of v2 reservoir parts.

No coordinator credentials, publication, or writes to the training run.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .fit import Head, configure_device, runtime_signature
from .observations import collate
from .pi_replay import load_recent


def train(manifest, output, teacher, steps, batch, seed, device, resume=False):
    payload = manifest.read_bytes()
    m = json.loads(payload)
    if (teacher not in (1, 2, 3) or min(steps, batch, m["feature_epoch"]) < 1
            or m["offset"] < 1 or m["gamma"] != 2 or not m["parts"]):
        raise ValueError("invalid post-migration Π fit")
    signed = dict(format="vr-manual-pi-v2", corpus=hashlib.sha256(payload).hexdigest(),
                  teacher=teacher, batch=batch, seed=seed, runtime=runtime_signature(device))
    if output.exists() and not resume:
        raise ValueError("output exists; use --resume")
    def paths():
        for item in m["parts"]:
            path = manifest.parent / item["path"]
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != item["sha256"]:
                    raise ValueError("Π part digest mismatch")
            yield path
    data = load_recent(paths(), m["capacity"], m["epoch_seen"], m["iteration"], epoch=m["feature_epoch"])
    ids = np.flatnonzero(data.teacher == teacher)
    if not len(ids):
        raise ValueError("no rows for requested learner")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    arch = Head(**m["head"])
    model, _ = arch.build("Pi", device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, foreach=False, fused=False)
    start = 0
    if resume:
        state = torch.load(output, map_location=device, weights_only=True)
        if state["spec"] != signed or state["head"] != arch.descriptor() or state["step"] > steps:
            raise ValueError("incompatible Π checkpoint")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start, rng.bit_generator.state = state["step"], state["rng"]
    for step in range(start+1, steps+1):
        sel = rng.choice(ids, batch)
        x = collate([data.observations[i] for i in sel], device)
        features = torch.from_numpy(data.features[sel]).to(device)
        if not torch.equal(features, model.features(x[0])):
            raise ValueError("Π observation/feature mismatch")
        target = torch.from_numpy(data.targets[sel]).float().to(device)
        if (not torch.isfinite(target).all() or (target < 0).any() or target.masked_select(~x[-1]).any()
                or not torch.allclose(target.sum(1), torch.ones_like(target[:, 0]), atol=1e-6)):
            raise ValueError("invalid Π strategy target")
        logp = model.feature_logits(*x, features).masked_fill(~x[-1], -torch.inf).log_softmax(-1)
        weight = torch.from_numpy(((data.ages[sel]+m["offset"])/(m["iteration"]+m["offset"]))**m["gamma"]).to(device)
        loss = -(weight * (target * logp.masked_fill(~x[-1], 0)).sum(1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step % 16 == 0 or step == steps:
            with NamedTemporaryFile(dir=output.parent, delete=False) as f:
                try:
                    torch.save(dict(spec=signed, head=arch.descriptor(), model=model.state_dict(),
                                    optimizer=opt.state_dict(), step=step, rng=rng.bit_generator.state), f)
                    f.flush()
                    os.fsync(f.fileno())
                    os.replace(f.name, output)
                finally:
                    Path(f.name).unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--teacher", required=True, type=int)
    p.add_argument("--steps", required=True, type=int)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    train(a.manifest, a.output, a.teacher, a.steps, a.batch, a.seed, configure_device("cpu", a.threads), a.resume)
