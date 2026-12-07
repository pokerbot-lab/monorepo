"""Paired chipEV after an observed SB open jam, against frozen out-of-sample ranges."""
import argparse
import itertools
import json
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from ..proto.lab_pb2 import Observation
from .fit import Head, configure_device
from .hand_features import _tables
from .observations import collate
from .open_shove_pilot import verified
from .playground_export import PlaygroundHeads


def opening_key(o):
    # Ignore seats/suits, keep both stack sizes, blind level and exact clocks.
    return tuple(o.globals[:12]) + (o.globals[16]+o.globals[17],)


def hu_deal_key(o):
    """Same public HU deal from either side of the opening shove (ignore cards/seats)."""
    g = o.globals
    sb = 16+4*g[13]
    return (g[2],g[3],g[4],g[7],g[sb]+g[sb+1])


def positions(root, manifest, used):
    result = {}
    for ref in manifest:
        f = pq.ParquetFile(verified(root, ref))
        for b in f.iter_batches(columns=["step","active","chosen","observation","next_actor_view"]):
            for r in b.to_pylist():
                if r["step"] != 0 or r["active"] != 2:
                    continue
                o = Observation.FromString(r["observation"])
                if o.history or o.globals[13] != 0 or not o.legal & 32:
                    continue
                k = opening_key(o)
                if used is None:
                    result[k] = True
                elif r["chosen"] == 5 and k not in used:
                    v = Observation.FromString(r["next_actor_view"])
                    assert v.legal == 3 and v.globals[0] == 0 and v.globals[14] == 0
                    result.setdefault(k,(o,v))
    return result


def classes():
    hands = list(itertools.combinations(range(52),2))
    def key(a,b):
        return (*sorted((a%13,b%13)), a//13 == b//13)
    keys = sorted({key(a,b) for a,b in hands})
    ids = {v:i for i,v in enumerate(keys)}
    lut = np.array([[ids.get(key(a,b),-1) for b in range(52)] for a in range(52)])
    reps = [(a+1,b+1+(0 if suited else 13)) for a,b,suited in keys]
    freq = np.bincount([lut[a,b] for a,b in hands],minlength=169)/1326
    return hands, reps, lut, freq


def equity(seed):
    hands,reps,lut,freq = classes()
    rng = np.random.default_rng(seed)
    choose, ranks, suits = [x.numpy() for x in _tables()]
    powers = 14**np.arange(5,-1,-1)
    rank_score = ranks[:,:6].astype(np.int64) @ powers
    flush = suits[:,:6].astype(np.int64) @ powers
    flush[suits[:,6]<5] = 0
    bits = np.int64(1) << np.arange(52)
    def score(c):
        key = choose[np.arange(7),np.sort(c%13+1,axis=1)].sum(1)
        mask = bits[c].sum(1)
        return np.maximum(rank_score[key],flush[(mask[:,None]>>np.array([0,13,26,39]))&8191].max(1))
    count = np.zeros((169,169))
    wins,prior = count.copy(),count.copy()
    for i,hand in enumerate(reps):
        h = np.array(hand)-1
        deck = np.setdiff1d(np.arange(52),h)
        prior[i] = np.bincount([lut[a,b] for a,b in hands if a not in h and b not in h],minlength=169)/1225
        left = 65536
        while left:
            ids = rng.integers(0,50,size=(min(16384,2*left+32),7))
            v = deck[ids[(np.diff(np.sort(ids,axis=1),axis=1)!=0).all(1)][:left]]
            a,b = score(np.column_stack((np.broadcast_to(h,(len(v),2)),v[:,2:]))),score(v)
            cl = lut[v[:,0],v[:,1]]
            wins[i] += np.bincount(cl,(a>b)+.5*(a==b),minlength=169)
            count[i] += np.bincount(cl,minlength=169)
            left -= len(v)
    assert count.min()>0 and np.allclose(freq@prior,freq)
    return (wins+count.T-wins.T)/(count+count.T),prior


@torch.inference_mode()
def policy(models, obs, action):
    reps = classes()[1]
    acc = [[] for _ in models]
    for v in obs:
        o = Observation.FromString(v.SerializeToString())
        rows = []
        for h in reps:
            o.cards[:]=[*h,0,0,0,0,0]
            rows.append(o.SerializeToString())
        x = collate(rows,torch.device("cpu"))
        for m,l in zip(models,acc):
            l.append(m(*x)[:,action].numpy())
    return np.array(acc,dtype=float)


def prepare(root, exclude_panels=()):
    dev = configure_device("cpu",2)
    train = json.loads((root/"manifest.json").read_bytes())
    hold = json.loads((root/"holdout-manifest.json").read_bytes())
    assert train["iteration"] < hold["iteration"]
    used = positions(root,train["train"],None)
    bank = positions(root,hold["eval"],used)
    if exclude_panels:
        exclude = set()
        for path in exclude_panels:
            with np.load(path,allow_pickle=False) as data:
                exclude.update(hu_deal_key(Observation.FromString(bytes.fromhex(h))) for h in data["observations"])
        bank = {k:v for k,v in bank.items() if hu_deal_key(v[1]) not in exclude}
    keys = random.Random(20270104).sample(sorted(bank), min(len(bank),384))
    if len(keys)<100:
        raise ValueError("too few disjoint public starts")
    O,H = zip(*(bank[k] for k in keys))
    models = []
    for agent in (1,2,3):
        heads=[]
        for role in ("R","r"):
            s=torch.load(verified(root,hold["weights"][f"A{agent}-{role}"]),map_location=dev,weights_only=True)
            assert s["role"]==role and s["iteration"]==hold["iteration"]-1
            m,_=Head(**s["head"]).build(role,dev)
            m.load_state_dict(s["model"])
            heads.append(m)
        clock=hold["iteration"]-1+hold["offset"]
        models.append(torch.jit.script(PlaygroundHeads(*heads,1/(1+clock**-2.3)).eval()))
    s=policy(models,O,5)
    eq,pr=equity(20270105)
    reach=s@pr.T
    g=np.array([list(v.globals) for v in H])
    pot=2*np.minimum(g[:,16]+g[:,17], g[np.arange(len(g)),17+4*g[:,13]])
    ev=((s@(eq*pr).T)/np.maximum(reach,1e-30)*pot[:,None]-g[:,9,None])/g[:,7,None]
    # Within each opening condition on observing the shove (card removal).
    weights=reach*classes()[3]
    norms=weights.sum(2,keepdims=True)
    weights=np.where(norms>=.02,weights/np.maximum(norms,1e-30),0)
    np.savez(root/"audit.npz", weights=weights, ev=ev,
             observations=np.array([v.SerializeToString().hex() for v in H]))
    print(f"{len(keys)} fresh starts; eligible vs A1/A2/A3: {(norms[:,:,0]>=.02).sum(1)}",flush=True)


def score(root, candidate="exact", agent=None):
    configure_device("cpu",2)
    with np.load(root/"audit.npz",allow_pickle=False) as data:
        w,ev=data["weights"],data["ev"]
        obs=[Observation.FromString(bytes.fromhex(x)) for x in data["observations"]]
    names=("control",candidate)
    agents=(1,2,3) if agent is None else (agent,)
    p=[dict(zip(agents,policy([torch.jit.load(root/f"{s}-a{a}.pt",map_location="cpu").eval()
                               for a in agents],obs,1))) for s in names]
    units,den,loss=[],[],[]
    pairs=[(a,b) for a,b in itertools.permutations((1,2,3),2) if a in agents]
    for a,b in pairs:
        o=b-1
        d=p[1][a]-p[0][a]
        # Positive for an improvement; positive loss deltas indicate harm.
        units.append([(w[o]*v).sum(1) for v in (ev[o]*d,np.maximum(-ev[o],0)*d,-np.maximum(ev[o],0)*d)])
        den.append(w[o].sum(1))
        loss.append([(w[o]*(np.maximum(-ev[o],0)*v[a]+np.maximum(ev[o],0)*(1-v[a]))).sum()/w[o].sum() for v in p])
    u,den=np.asarray(units),np.asarray(den)
    point=u.sum(2)/den.sum(1)[:,None]
    n=len(obs)
    counts=np.random.default_rng(20270106).multinomial(n,np.full(n,1/n),size=5000)
    boot=((u@counts.T)/(den@counts.T)[:,None,:]).mean(0)
    excess=np.array([v.globals[17+4*v.globals[13]] > v.globals[17]+v.globals[9] for v in obs])
    groups={}
    for label,valid in [("unmatched_chips",excess),("no_unmatched_chips",~excess)]:
        ng=int(valid.sum())
        if not ng or (den[:,valid].sum(1)==0).any():
            groups[label]=dict(starts=ng)
            continue
        draws=np.random.default_rng(20270107).multinomial(ng,np.full(ng,1/ng),size=5000)
        ds=den[:,valid]@draws.T
        draws=draws[(ds>0).all(0)]
        sub=((u[:,:,valid]@draws.T)/(den[:,valid]@draws.T)[:,None,:]).mean(0)
        groups[label]=dict(starts=ng,mean=(u[:,:,valid].sum(2)/den[:,None,valid].sum(2)).mean(0).tolist(),
                           opening_ci95=np.quantile(sub,[.025,.975],axis=1).T.tolist())
    totals_key = "baseline_and_exact_total_loss" if candidate == "exact" else "control_and_candidate_total_loss"
    return dict(candidate=candidate,starts=n,columns=["gain_bb_per_faced_shove","extra_bad_call_loss","extra_missed_call_loss"],
                pairs=pairs,by_pair=point.tolist(),
                mean=point.mean(0).tolist(),opening_ci95=np.quantile(boot,[.025,.975],axis=1).T.tolist(),
                groups=groups,**{totals_key:np.mean(loss,axis=0).tolist()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["prepare","score"])
    p.add_argument("root",type=Path)
    p.add_argument("--candidate",choices=["exact","price","seat","equity","weighted"],default="exact")
    p.add_argument("--agent",type=int,choices=[1,2,3])
    p.add_argument("--exclude-panel",type=Path,action="append",default=[])
    a=p.parse_args()
    if a.stage=="prepare":
        prepare(a.root,a.exclude_panel)
    else:
        print(json.dumps(score(a.root,a.candidate,a.agent),indent=2,allow_nan=False))
