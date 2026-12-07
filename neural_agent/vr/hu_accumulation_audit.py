"""Audit sealed A2 cumulative fits on actual training rows and a common later EV panel."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from .losses import match_signed_scores
from .open_shove_eval import (Head, Observation, classes, collate, configure_device,
                              equity, hu_deal_key, policy, verified)
from .playground_export import PlaygroundHeads


def load(root, refs, iteration, offset, agent, dev):
    pair = []
    for role in ("R", "r"):
        s = torch.load(verified(root, refs[f"A{agent}-{role}"]), weights_only=True, map_location=dev)
        assert s["role"] == role and s["iteration"] == iteration
        h, _ = Head(**s["head"]).build(role, dev)
        h.load_state_dict(s["model"])
        pair.append(h.eval())
    return PlaygroundHeads(*pair, 1/(1+(iteration+offset)**-2.3)).eval()


def rows(root, refs, it, used):
    found = []
    for ref in refs:
        starts = {}
        cols = ["iteration","episode","step","active","relative_actor","lineup","chosen","observation","target"]
        for batch in pq.ParquetFile(verified(root, ref)).iter_batches(columns=cols):
            step, active = batch.column("step"), batch.column("active")
            batch = batch.filter(pc.and_(pc.equal(active,2),pc.or_(pc.equal(step,0),pc.equal(step,1))))
            for v in batch.to_pylist():
                assert v["iteration"] == it
                if v["step"] not in (0,1) or v["active"] != 2:
                    continue
                o = Observation.FromString(v["observation"])
                if v["step"] == 0:
                    used.add(hu_deal_key(o))
                    if v["chosen"] == 5:
                        starts[v["episode"]] = o
                elif (v["episode"] in starts and v["relative_actor"] == 0 and
                      v["lineup"] & 7 == 2 and o.legal == 3 and o.globals[14] == 0):
                    opp = (v["lineup"] >> (3*o.globals[13])) & 7
                    if opp in (1,3):
                        sb = starts[v["episode"]]
                        assert not sb.history and sb.globals[13] == 0 and hu_deal_key(o) == hu_deal_key(sb)
                        found.append((sb, o, opp, v["target"], v["episode"]))
    return found


def gap(x):
    return x[:,1] - x[:,0]


def sampled_outputs(found, prev, new, eq, pr, dev):
    # Condition on this row's opponent, hole cards, and the behavior that made the shove:
    # on A2 advantage rows the SB was not the traverser, hence no exploration correction.
    _, _, lut, _ = classes()
    records = []
    for opp in (1,3):
        subset = [(s,o,y,id_) for s,o,a,y,id_ in found if a == opp]
        if not subset:
            continue
        sb, bb, ys, episodes = zip(*subset)
        jam = policy([prev[opp]], sb, 5)[0]
        ids = np.array([lut[o.cards[0]-1,o.cards[1]-1] for o in bb])
        reach = (jam*pr[ids]).sum(1)
        assert (reach>0).all()
        eq_call = (jam*pr[ids]*eq[ids]).sum(1)/reach
        g = np.array([list(o.globals) for o in bb])
        pot = 2*np.minimum(g[:,16]+g[:,17], g[np.arange(len(g)),17+4*g[:,13]])
        ev = (eq_call*pot-g[:,9])/g[:,7]
        for i in range(0,len(bb),128):
            x = collate([o.SerializeToString() for o in bb[i:i+128]],dev)
            a = torch.tensor(ys[i:i+128], dtype=torch.float64)
            previous = prev[2].cumulative(*x)
            pos = previous.double().clamp_min(0)*prev[2].discount
            r = prev[2].instant(*x).double()
            raw = new.cumulative(*x).double()
            # The supervised target is built in float32; gameplay scores use double.
            target = (previous.float().clamp_min(0)*prev[2].discount+a.float()).clamp(-8,8)
            after = raw.clamp_min(0)*new.discount
            for idx, values in enumerate(zip(ev[i:i+128],gap(pos).tolist(),gap(r).tolist(),gap(a).tolist(),
                                              gap(target).tolist(),gap(raw).tolist(),gap(after).tolist()),i):
                records.append(dict(episode=episodes[idx],public=hu_deal_key(bb[idx]),opponent=opp,
                                    **dict(zip(("ev","old","r","a","target","raw","after"),values))))
    return records


def train_rows(found, prev, new, eq, pr, dev):
    records = sampled_outputs(found,prev,new,eq,pr,dev)
    ev, old, r, a, target, raw, after = (np.array([v[k] for v in records])
                                          for k in ("ev","old","r","a","target","raw","after"))
    result = {}
    for name, mask in {"all":np.ones(len(ev),bool),"losing":ev<0,
                       "conflict_losing":(ev<0)&(old>0)&(r<0),
                       "conflict_losing_over_half_bb":(ev<-.5)&(old>0)&(r<0)}.items():
        result[name] = dict(rows=int(mask.sum()))
        if mask.any():
            result[name].update({k:float(v[mask].mean()) for k,v in dict(
                ev_bb=ev,old_positive_gap=old,A_gap=a,negative_A=a<0,
                target_gap=target,new_raw_gap=raw,new_positive_gap=after,
                positive_gap_change=after-old,raw_minus_target=raw-target).items()})
    return result


def panel(path, used, snapshots, dev):
    with np.load(path,allow_pickle=False) as t:
        obs = [Observation.FromString(bytes.fromhex(h)) for h in t["observations"]]
        keep = [i for i,o in enumerate(obs) if hu_deal_key(o) not in used]
        w, ev = t["weights"][[0,2]][:,keep], t["ev"][[0,2]][:,keep]
    denom = w.sum((1,2))
    assert len(keep)>0 and (denom>0).all()
    def avg(v):
        return float(((v*w).sum((1,2))/denom).mean())
    reps = classes()[1]
    scores = [[] for _ in snapshots]
    for i in keep:
        o = obs[i]
        batch = []
        for h in reps:
            o.cards[:] = [*h,0,0,0,0,0]
            batch.append(o.SerializeToString())
        x = collate(batch,dev)
        for m, dest in zip(snapshots,scores):
            pos = m.cumulative(*x).double().clamp_min(0)*m.discount
            r = m.instant(*x).double()
            dest.append(torch.stack([gap(pos),gap(r),match_signed_scores(pos+r,x[-1])[:,1]],1).numpy())
    out = []
    for raw in scores:
        R,r,p = np.array(raw).transpose(2,0,1)
        bad = np.maximum(-ev,0)*p
        miss = np.maximum(ev,0)*(1-p)
        out.append(dict(bad_call_bb=avg(bad),missed_call_bb=avg(miss),
                        conflict_bad_call_bb=avg(bad*((R>0)&(r<0)))))
    return dict(openings=len(keep),eligible=denom.round().astype(int).tolist(),
                snapshots=dict(zip(("I142","I143","I144"),out)))


@torch.inference_mode()
def main(root, old):
    dev = configure_device("cpu",2)
    m, mid, last = [json.loads(p.read_bytes()) for p in (root/"manifest.json",
                      old/"holdout-manifest.json",root/"holdout-manifest.json")]
    assert [j["iteration"] for j in (m,mid,last)] == [143,144,145]
    snaps = [{a:load(p,j["weights"],j["iteration"]-1,j["offset"],a,dev) for a in agents}
             for p,j,agents in [(root,m,(1,2,3)),(old,mid,(1,2,3)),(root,last,(2,))]]
    eq,pr = equity(20270108)
    used = set()
    fits = {}
    for k,(p,j,refs) in enumerate([(root,m,m["train"]),(old,mid,mid["eval"])]):
        found = rows(p,refs,j["iteration"],used)
        fits[str(j["iteration"])] = train_rows(found,snaps[k],snaps[k+1][2],eq,pr,dev)
    return dict(agent=2,advantage_units="fraction of 1500 chips",fits=fits,
                panel=panel(root/"audit.npz",used,[m[2] for m in snaps],dev))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("hu_inputs",type=Path)
    p.add_argument("open_shove",type=Path)
    args = p.parse_args()
    print(json.dumps(main(args.hu_inputs,args.open_shove),indent=2,allow_nan=False))
