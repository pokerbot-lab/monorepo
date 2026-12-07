"""Paired CPU R-only fit. Upweight public HU shove responses, never a hand or a target sign."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from .losses import cumulative_target
from .open_shove_eval import Head, Observation, PlaygroundHeads, collate, configure_device, verified


def start_id(o):
    g = o.globals
    stacks = [g[16+4*k]+g[17+4*k] for k in range(3)]
    seats = [g[13],g[14]] if g[1]==2 else [(g[12]+i)%3 for i in range(3)]
    key = [g[1],g[2],g[3],g[4],g[7],*[stacks[i] for i in seats]]
    return int.from_bytes(hashlib.blake2b(json.dumps(key).encode(),digest_size=8).digest(),"little")


def read_split(root, plan):
    buckets = [[],[]]
    cols = ["iteration","episode","step","active","relative_actor","lineup","chosen","observation","target"]
    for ref in plan["train"]:
        starts = {}
        for batch in pq.ParquetFile(verified(root,ref)).iter_batches(columns=cols):
            step, rel = batch.column("step"), batch.column("relative_actor")
            for v in batch.filter(pc.or_(pc.equal(step,0),pc.and_(pc.greater(step,0),pc.equal(rel,0)))).to_pylist():
                assert v["iteration"]==plan["iteration"]
                if v["step"]==0:
                    o=Observation.FromString(v["observation"])
                    starts[v["episode"]]=(start_id(o),v["active"]==2 and o.globals[13]==0 and v["chosen"]==5)
                if v["relative_actor"]!=0 or v["lineup"]&7!=plan["agent"]:
                    continue
                public,opened=starts[v["episode"]]
                o=Observation.FromString(v["observation"])
                response=(opened and v["step"]==1 and o.globals[0]==0 and o.globals[14]==0
                          and o.legal==3 and o.globals[19+4*o.globals[13]]==2)
                buckets[int(public%5==0)].append((v["observation"],v["target"],response,public,len(o.history)))
    assert buckets[0] and buckets[1]
    return buckets


def state_model(root,plan,role,dev):
    s=torch.load(verified(root,plan["weights"][f'A{plan["agent"]}-{role}']),map_location=dev,weights_only=True)
    assert s["role"]==role and s["iteration"]==plan["iteration"]-1
    net,_=Head(**s["head"]).build(role,dev)
    net.load_state_dict(s["model"])
    return net,s["adamw"]


@torch.no_grad()
def materialize(rows,base,clock,dev):
    obs,y,jam,public,h=zip(*rows)
    lengths=np.array(h)
    raw=torch.tensor(y,dtype=torch.float32)
    targets=torch.empty_like(raw)
    order=np.argsort(lengths,kind="stable")
    for k in range(0,len(order),128):
        ix=order[k:k+128]
        x=collate([obs[i] for i in ix],dev)
        targets[ix]=cumulative_target(base(*x),raw[ix],x[-1],clock,2.3).clamp(-8,8)
    return obs,targets,np.array(jam),np.array(public,dtype=np.uint64),lengths


def general_metrics(control,weighted,public):
    # Row-mean error, cluster uncertainty by public opening (all its redeals together).
    _,inv=np.unique(public,return_inverse=True)
    diff=weighted-control
    delta=diff.mean()
    sums=np.bincount(inv,weights=diff-delta)
    ng=len(sums)
    width=1.96*np.sqrt(ng/max(1,ng-1)*np.sum(sums*sums))/len(diff)
    return dict(rows=len(diff),public_starts=ng,control=float(control.mean()),
                weighted=float(weighted.mean()),delta=float(delta),public_ci95=[delta-width,delta+width])


@torch.inference_mode()
def general_score(bank,models,dev):
    obs,targets,jam,public,length=bank
    err=np.empty((2,len(obs)))
    order=np.argsort(length,kind="stable")
    for k in range(0,len(order),128):
        ix=order[k:k+128]
        x=collate([obs[i] for i in ix],dev)
        for i,m in enumerate(models):
            err[i,ix]=(m(*x)-targets[ix]).masked_fill(~x[-1],0).square().sum(1).numpy()
    return {key:general_metrics(err[0,mask],err[1,mask],public[mask])
            for key,mask in [("all",np.ones(len(obs),bool)),("response",jam),("other",~jam)] if mask.any()}


def train(root):
    dev=configure_device("cpu",2)
    j=json.loads((root/"manifest.json").read_bytes())
    base,adam=state_model(root,j,"R",dev)
    instant,_=state_model(root,j,"r",dev)
    base.eval().requires_grad_(False)
    instant.eval().requires_grad_(False)
    clock=j["iteration"]+j["offset"]
    train_rows,hold_rows=read_split(root,j)
    train=materialize(train_rows,base,clock,dev)
    hold=materialize(hold_rows,base,clock,dev)
    del train_rows,hold_rows
    obs,target,jam,public,length=train
    assert set(public).isdisjoint(hold[3]) and jam.any() and hold[2].any()
    print(f"train={len(obs)} responses={jam.sum()}, holdout={len(hold[0])} responses={hold[2].sum()}",flush=True)
    models,opts=[],[]
    for _ in range(2):
        model=copy.deepcopy(base).requires_grad_(True).train()
        opt=torch.optim.AdamW(model.parameters(),foreach=False,fused=False)
        opt.load_state_dict(copy.deepcopy(adam))
        models.append(model)
        opts.append(opt)
    rng=np.random.default_rng(j["seed"])
    steps=0
    for epoch in range(j["epochs"]):
        order=rng.permutation(len(obs))
        for k in range(0,len(order),j["batch"]):
            ix=order[k:k+j["batch"]]
            ix=ix[np.argsort(length[ix],kind="stable")]
            den=[len(ix),len(ix)+(j["weight"]-1)*int(jam[ix].sum())]
            for opt in opts:
                opt.zero_grad(set_to_none=True)
            for a in range(0,len(ix),j["micro"]):
                sub=ix[a:a+j["micro"]]
                x=collate([obs[i] for i in sub],dev)
                weights=torch.from_numpy(1+(j["weight"]-1)*jam[sub].astype(np.float32))
                for i,m in enumerate(models):
                    err=(m(*x)-target[sub]).masked_fill(~x[-1],0).square().sum(1)
                    ((err if i==0 else err*weights).sum()/den[i]).backward()
            for m,opt in zip(models,opts):
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            steps+=1
        print(f"epoch {epoch+1}, paired steps={steps}",flush=True)
    digests={}
    for name,m in zip(("control","weighted"),models):
        path=root/f'{name}-a{j["agent"]}.pt'
        torch.jit.script(PlaygroundHeads(m.eval(),instant,1/(1+clock**-2.3)).eval()).save(str(path))
        digests[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    report=dict(agent=j["agent"],iteration=j["iteration"],weight=j["weight"],steps_per_fit=steps,
                train_rows=len(obs),train_responses=int(jam.sum()),train_public_starts=len(set(public)),
                sha256=digests,general_holdout=general_score(hold,models,dev))
    (root/"fit.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report["general_holdout"]["all"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    train(p.parse_args().root)
