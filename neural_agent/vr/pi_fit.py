"""Offline Π fit from sealed v2 reservoir parts: one teacher, or all live learners.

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


def paper_pi_errors(probabilities, target, legal, weights):
    """Alg. 1 line 13, per row; the caller averages over the logical minibatch."""
    return weights * (probabilities-target).masked_fill(~legal,0).square().sum(1)


def time_weights(ages, m):
    return ((ages+m["offset"])/(m["iteration"]+m["offset"]))**m["gamma"]


@torch.inference_mode()
def validate(model, data, ids, m, device):
    total = ce = baseline = entropy = mse = uniform_mse = 0.
    for k in range(0,len(ids),128):
        sel = ids[k:k+128]
        x = collate([data.observations[i] for i in sel], device)
        p = torch.from_numpy(data.targets[sel]).to(device)
        if (not torch.isfinite(p).all() or (p < 0).any() or p.masked_select(~x[-1]).any()
                or not torch.allclose(p.sum(1),torch.ones_like(p[:,0]),atol=1e-6)):
            raise ValueError("invalid held-out teacher distribution")
        logp = model.feature_logits(*x,model.features(x[0])).masked_fill(~x[-1],-torch.inf).log_softmax(-1)
        w = torch.from_numpy(time_weights(data.ages[sel],m)).to(device)
        uniform = x[-1]/x[-1].sum(1,keepdim=True)
        mse += float(paper_pi_errors(logp.exp(),p,x[-1],w).sum())
        uniform_mse += float(paper_pi_errors(uniform,p,x[-1],w).sum())
        total += float(w.sum())
        ce -= float((w*(p*logp.masked_fill(~x[-1],0)).sum(1)).sum())
        baseline += float((w*x[-1].sum(1).double().log()).sum())
        entropy -= float((w*torch.special.xlogy(p,p).sum(1)).sum())
    return dict(rows=len(ids),paper_loss=mse/len(ids),uniform_loss=uniform_mse/len(ids),
                weighted_ce=ce/total,uniform_ce=baseline/total,teacher_entropy=entropy/total)


def train(manifest, output, teacher, steps, batch, seed, device, resume=False):
    payload = manifest.read_bytes()
    m = json.loads(payload)
    pooled = teacher is None
    if (not pooled and teacher not in (1, 2, 3) or min(steps, batch, m["feature_epoch"]) < 1
            or m["offset"] < 1 or m["gamma"] != 2 or not m["parts"]):
        raise ValueError("invalid post-migration Π fit")
    signed = dict(format="vr-manual-pi-v2", corpus=hashlib.sha256(payload).hexdigest(),
                  teacher=teacher, batch=batch, seed=seed, runtime=runtime_signature(device))
    if pooled:
        signed.update(format="vr-pooled-paper-pi-v1",teachers=[1,2,3],loss="time-weighted-legal-squared-error",
                      optimizer="Adam",learning_rate=1e-3,microbatch=min(128,batch))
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
    ids = np.flatnonzero(np.isin(data.teacher,[1,2,3]) if pooled else data.teacher == teacher)
    if not len(ids):
        raise ValueError("no rows for requested learner")
    val_n = m.get("validation_slots",0)
    if not 0 <= val_n < len(ids):
        raise ValueError("not enough distinct teacher slots for holdout")
    if val_n:
        # Partition live slots AFTER materializing deltas, before drawing any minibatch.
        idx = np.random.default_rng(seed+(teacher or 0)).choice(len(ids),val_n,replace=False)
        held, ids = ids[idx], np.delete(ids,idx)
    teachers = [1,2,3] if pooled else [teacher]
    counts = {str(t):int((data.teacher[ids]==t).sum()) for t in teachers}
    if not all(counts.values()) or val_n and not all((data.teacher[held]==t).any() for t in teachers):
        raise ValueError("missing learner in Pi train/validation split")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    arch = Head(**m["head"])
    model, _ = arch.build("Pi", device)
    opt = (torch.optim.Adam(model.parameters(),lr=1e-3,foreach=False,fused=False) if pooled else
           torch.optim.AdamW(model.parameters(),lr=3e-4,foreach=False,fused=False))
    start = 0
    if resume:
        state = torch.load(output, map_location=device, weights_only=True)
        if state["spec"] != signed or state["head"] != arch.descriptor() or state["step"] > steps:
            raise ValueError("incompatible Π checkpoint")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start, rng.bit_generator.state = state["step"], state["rng"]
    for step in range(start+1, steps+1):
        selected = rng.choice(ids,batch,replace=not pooled)
        micro = signed.get("microbatch",batch)
        opt.zero_grad(set_to_none=True)
        for k in range(0,batch,micro):
            sel=selected[k:k+micro]
            x = collate([data.observations[i] for i in sel], device)
            features = torch.from_numpy(data.features[sel]).to(device)
            if not torch.equal(features, model.features(x[0])):
                raise ValueError("Π observation/feature mismatch")
            target = torch.from_numpy(data.targets[sel]).float().to(device)
            if (not torch.isfinite(target).all() or (target < 0).any() or target.masked_select(~x[-1]).any()
                    or not torch.allclose(target.sum(1), torch.ones_like(target[:,0]), atol=1e-6)):
                raise ValueError("invalid Π strategy target")
            logits = model.feature_logits(*x, features).masked_fill(~x[-1], -torch.inf)
            weight = torch.from_numpy(time_weights(data.ages[sel],m)).to(device)
            if pooled:
                errors=paper_pi_errors(logits.softmax(-1),target,x[-1],weight)
            else:
                errors=-weight*(target*logits.log_softmax(-1).masked_fill(~x[-1],0)).sum(1)
            (errors.sum()/batch).backward()
        if not pooled:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step % 16 == 0 or step == steps:
            metrics = validate(model.eval(),data,held,m,device) if val_n and step==steps else None
            if metrics and pooled:
                metrics["by_teacher"] = {str(t):validate(model,data,held[data.teacher[held]==t],m,device)
                                         for t in teachers}
            model.train()
            with NamedTemporaryFile(dir=output.parent, delete=False) as f:
                try:
                    torch.save(dict(spec=signed, head=arch.descriptor(), model=model.state_dict(),
                                    optimizer=opt.state_dict(), step=step, rng=rng.bit_generator.state,
                                    validation=metrics,train_slots=len(ids),train_slots_by_teacher=counts), f)
                    f.flush()
                    os.fsync(f.fileno())
                    os.replace(f.name, output)
                finally:
                    Path(f.name).unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--teacher",type=int,choices=[1,2,3])
    mode.add_argument("--pool-learners",action="store_true",help="fit ONE policy to all live-teacher slots (IDs 1..3)")
    p.add_argument("--steps", required=True, type=int)
    p.add_argument("--batch", type=int, help="logical batch (default: 2048 pooled, 128 diagnostic)")
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    batch = (2048 if a.pool_learners else 128) if a.batch is None else a.batch
    train(a.manifest, a.output, a.teacher, a.steps, batch, a.seed, configure_device("cpu", a.threads), a.resume)
