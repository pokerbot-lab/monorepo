"""Publish one pooled A1/A2/A3 CPU TorchScript policy after offline validation."""
import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

import torch

from .fit import Head, configure_device


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def probe(model):
    # Preflop fold/call, postflop check/raise, and a forced single legal action.
    cards=torch.tensor([[2,7,0,0,0,0,0],[11,13,3,7,19,0,0],[12,26,4,8,22,32,41]])
    g=torch.zeros(3,32)
    g[:,0]=torch.tensor([0,1,3])
    g[:,1],g[:,7],g[:,15],g[:,16]=2,20,1500,490
    legal=torch.tensor([[1,1,0,0,0,0],[0,1,0,1,0,1],[0,1,0,0,0,0]],dtype=torch.bool)
    with torch.inference_mode():
        p=model(cards,g,torch.zeros(3,1,6,dtype=torch.long),torch.zeros(3,1,dtype=torch.bool),legal)
    if (p.shape!=legal.shape or p.dtype!=torch.float32 or not torch.isfinite(p).all()
            or (p<0).any() or p.masked_select(~legal).any() or not torch.allclose(p.sum(1),torch.ones(3),atol=1e-6)):
        raise ValueError("invalid Pi inference probabilities")
    return p


def verify(directory):
    m=json.loads((directory/"manifest.json").read_bytes())
    path=directory/"model.pt"
    if m["format"]!="pokerlab-vr-pi-v1" or sha(path)!=m["model_sha256"]:
        raise ValueError("invalid Pi bundle or model SHA")
    extra={"pi.json":""}
    model=torch.jit.load(path,map_location="cpu",_extra_files=extra).eval()
    if json.loads(extra["pi.json"])!={k:v for k,v in m.items() if k!="model_sha256"}:
        raise ValueError("embedded Pi identity differs from manifest")
    probe(model)
    return m


def publish(manifest, checkpoint, out, run, iteration):
    m=json.loads(manifest.read_bytes())
    state=torch.load(checkpoint,map_location="cpu",weights_only=True)
    spec=state["spec"]
    if (m["format"]!="vr-pi-corpus-v1" or (m["run"],m["iteration"])!=(run,iteration)
            or spec["format"]!="vr-pooled-paper-pi-v1" or spec["teachers"]!=[1,2,3]
            or spec["loss"]!="time-weighted-legal-squared-error" or spec["optimizer"]!="Adam"
            or spec["learning_rate"]!=1e-3 or spec["batch"]!=m["batch"]
            or spec["corpus"]!=sha(manifest) or state["step"]!=m["steps"] or spec["seed"]!=m["seed"]
            or state["head"]!=m["head"]):
        raise ValueError("wrong run, cutoff, teacher, corpus, architecture or incomplete checkpoint")
    val=state.get("validation")
    if (not val or not val["rows"]==m["validation_slots"]>0
            or not all(math.isfinite(val[k]) for k in ("paper_loss","uniform_loss","weighted_ce","uniform_ce","teacher_entropy"))
            or val["paper_loss"]>=val["uniform_loss"]):
        raise ValueError("Pi release requires held-out paper loss below legal-uniform loss")
    meta=dict(format="pokerlab-vr-pi-v1",role="Pi",run=run,iteration=iteration,teachers=[1,2,3],
              feature_epoch=m["feature_epoch"],offset=m["offset"],gamma=m["gamma"],steps=state["step"],
              seed=spec["seed"],batch=spec["batch"],head=m["head"],train_slots=state["train_slots"],
              train_slots_by_teacher=state["train_slots_by_teacher"],
              loss=spec["loss"],optimizer=spec["optimizer"],learning_rate=spec["learning_rate"],microbatch=spec["microbatch"],
              validation=val,corpus_sha256=spec["corpus"],checkpoint_sha256=sha(checkpoint),
              plan_sha256=m["plan_sha256"],rules=m["rules"],observation="obs-v2:grid-v1",
              output="masked-probabilities:f32[B,6]")
    if out.exists():
        saved=verify(out)
        if {k:v for k,v in saved.items() if k!="model_sha256"}!=meta:
            raise ValueError("refusing to overwrite a different Pi release")
        return saved
    model,_=Head(**state["head"]).build("Pi",torch.device("cpu"))
    model.load_state_dict(state["model"])
    model.eval()
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix=".pi-release-") as tmp:
        stage=Path(tmp)/"bundle"
        stage.mkdir()
        path=stage/"model.pt"
        torch.jit.save(torch.jit.script(model),str(path),_extra_files={"pi.json":json.dumps(meta)})
        meta["model_sha256"]=sha(path)
        (stage/"manifest.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
        verify(stage)
        torch.testing.assert_close(probe(torch.jit.load(path).eval()),probe(model),atol=1e-6,rtol=1e-5)
        stage.rename(out)
    return meta


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    export=sub.add_parser("export")
    for arg in ("manifest","checkpoint","out"):
        export.add_argument(arg,type=Path)
    export.add_argument("--run",required=True)
    export.add_argument("--iteration",required=True,type=int)
    sub.add_parser("verify").add_argument("out",type=Path)
    a=p.parse_args()
    configure_device("cpu",2)
    info=verify(a.out) if a.cmd=="verify" else publish(a.manifest,a.checkpoint,a.out,a.run,a.iteration)
    print(json.dumps(info,indent=2,allow_nan=False))
