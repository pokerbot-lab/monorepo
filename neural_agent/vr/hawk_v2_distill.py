"""Distill A2's encoder plus a new policy head into one Hawk V2 policy."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .fit import Head, configure_device
from .networks import FeaturePolicyHead
from .observations import collate
from .pi_replay import load_recent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path, help="Pi corpus directory with manifest.json and parts")
    p.add_argument("a2_r", type=Path, help="A2 R checkpoint")
    p.add_argument("out", type=Path, help="output directory")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--rows", type=int, default=30000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    dev = configure_device(a.device, a.threads)
    manifest_path = a.corpus / "manifest.json"
    m = json.loads(manifest_path.read_bytes())
    parts = [a.corpus / x["path"] for x in m["parts"]]
    for part, ref in zip(parts, m["parts"]):
        if hashlib.sha256(part.read_bytes()).hexdigest() != ref["sha256"]:
            raise ValueError(f"corpus part digest mismatch: {part.name}")
    data = load_recent(parts, m["capacity"], m["epoch_seen"], m["iteration"], epoch=m["feature_epoch"])
    ids = np.flatnonzero(data.teacher == 2)
    if len(ids) < 1000:
        raise ValueError("not enough teacher-2 rows")
    rng = np.random.default_rng(20261231)
    ids = ids[rng.permutation(len(ids))[:a.rows]]
    hold_n = max(1, len(ids) // 5)
    hold, train = ids[:hold_n], ids[hold_n:]
    head = Head(256, 3, 512, 1891073, 1891073, hand_features=True)
    model, count = head.build("Pi", dev)
    source = torch.load(a.a2_r, map_location=dev, weights_only=True)
    if source.get("role") != "R" or source.get("head") != head.descriptor():
        raise ValueError("A2 checkpoint is not the expected 256-wide R head")
    missing, unexpected = model.load_state_dict(source["model"], strict=False)
    if unexpected or any(not k.startswith("head.") for k in missing):
        raise ValueError(f"unexpected A2 tensor inventory: missing={missing[:4]} unexpected={unexpected[:4]}")
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, foreach=False, fused=False)
    loss_fn = torch.nn.CrossEntropyLoss()
    model.train()
    for step in range(a.steps):
        ix = train[rng.permutation(len(train))[:a.batch]]
        x = collate([data.observations[i] for i in ix], dev)
        features = torch.from_numpy(data.features[ix]).to(dev)
        target = torch.from_numpy(data.targets[ix]).float().to(dev)
        logits = model.feature_logits(*x, features).masked_fill(~x[-1], -torch.inf)
        loss = loss_fn(logits, target.argmax(1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if step % 100 == 0:
            print(step, float(loss), flush=True)
    model.eval()
    correct = total = 0
    ce = 0.
    with torch.inference_mode():
        for k in range(0, len(hold), 128):
            ix = hold[k:k + 128]
            x = collate([data.observations[i] for i in ix], dev)
            features = torch.from_numpy(data.features[ix]).to(dev)
            target = torch.from_numpy(data.targets[ix]).float().to(dev)
            logp = model.feature_logits(*x, features).masked_fill(~x[-1], -torch.inf).log_softmax(-1)
            ce -= float((target * logp.masked_fill(~x[-1], 0)).sum(1).sum())
            correct += int((logp.argmax(1) == target.argmax(1)).sum())
            total += len(ix)
    metrics = dict(rows=len(ids), train_rows=len(train), holdout_rows=len(hold), steps=a.steps,
                   batch=a.batch, parameters=count, top1=correct / total, cross_entropy=ce / total)
    a.out.mkdir(parents=True, exist_ok=True)
    torch.jit.script(model).save(str(a.out / "model.pt"))
    (a.out / "manifest.json").write_text(json.dumps(dict(
        format="hawk-v2-policy-v1", source="A2-R", a2_sha256=hashlib.sha256(a.a2_r.read_bytes()).hexdigest(),
        corpus_iteration=m["iteration"], feature_epoch=m["feature_epoch"], head=head.descriptor(),
        metrics=metrics), indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
