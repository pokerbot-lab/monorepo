"""Compare frozen Q(call)-Q(fold) to independently estimated shove-range chipEV."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from ..proto.lab_pb2 import Observation
from .fit import Head, configure_device
from .observations import collate
from .open_shove_eval import classes
from .open_shove_pilot import verified
from .playground_export import PlaygroundHeads


@torch.inference_mode()
def audit(root):
    dev=configure_device("cpu",2)
    j=json.loads((root/"holdout-manifest.json").read_bytes())
    def head(name):
        state=torch.load(verified(root,j["weights"][name]),weights_only=True,map_location=dev)
        role=name.split("-")[-1]
        assert state["role"]==role and state["iteration"]==j["iteration"]-1
        m,_=Head(**state["head"]).build(role,dev)
        m.load_state_dict(state["model"])
        return m.eval()
    qnet=head("Q")
    clock=j["iteration"]-1+j["offset"]
    models=[PlaygroundHeads(head(f"A{a}-R"),head(f"A{a}-r"),1/(1+clock**-2.3)).eval() for a in (1,2,3)]
    with np.load(root/"audit.npz",allow_pickle=False) as data:
        W,E=data["weights"],data["ev"]
        obs=[Observation.FromString(bytes.fromhex(x)) for x in data["observations"]]
    reps=classes()[1]
    sums={}
    for i,o in enumerate(obs):
        g=o.globals
        seat=g[13]
        bb=g[7]
        cost=g[9]
        cap=2*min(g[16]+g[17],g[17+4*seat])
        excess=g[8]+cost>cap
        assert g[14]==0 and o.legal==3 and g[19+4*seat]==2
        rows=[]
        for h in reps:
            o.cards[:]=[*h,0,0,0,0,0]
            rows.append(o.SerializeToString())
        x=collate(rows,dev)
        calls=[m(*x)[:,1].numpy() for m in models]
        for a,b in itertools.permutations(range(3),2):
            w,ev=W[b,i],E[b,i]
            if w.sum()==0:
                continue
            actor=torch.zeros(len(reps),dtype=torch.long)
            lineup=torch.full_like(actor,(a+1) | ((b+1) << (3*seat)))
            q=qnet(*x,actor,lineup).numpy()*1500/bb
            diff=q[:,1]-q[:,0]
            p=calls[a]
            bad=np.maximum(-ev,0)*p
            neterr=diff-ev
            values=np.array([1.,w@neterr,w@abs(neterr),w@(q[:,0]+g[17]/bb),
                w@bad,w@(bad*(diff>0)),w@((ev<0)*p),w@((ev<0)*p*neterr)])
            for key in ["all","refund" if excess else "covered",f"SB_at_{seat}",
                        "price_under_33pct" if cost/cap<1/3 else "price_33pct_plus",
                        "depth_under_5BB" if cap/(2*bb)<5 else "depth_5BB_plus",
                        f"A{a+1}_vs_A{b+1}"]:
                sums[key]=sums.get(key,0)+values
    result={}
    for key,(n,bias,mae,foldbias,loss,agree,badp,baderr) in sums.items():
        result[key]=dict(matchup_openings=int(n),bias_bb=bias/n,mae_bb=mae/n,fold_bias_bb=foldbias/n,
                         bad_call_loss_bb=loss/n,bad_call_loss_with_positive_Q_fraction=agree/loss if loss else None,
                         bias_on_bad_calls_bb=baderr/badp if badp else None)
    return dict(iteration=j["iteration"]-1,groups=result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    print(json.dumps(audit(p.parse_args().root),allow_nan=False,indent=2))
