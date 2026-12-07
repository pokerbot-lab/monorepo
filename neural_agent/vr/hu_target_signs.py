"""Count sign errors after actual sealed R fits; never substitute an offline retrain."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .hu_accumulation_audit import configure_device, equity, load, rows, sampled_outputs


def describe(data):
    results = {}
    for name, predicate in [
        ("all", lambda v: True),
        ("losing", lambda v: v["ev"] < 0),
        ("conflict_losing", lambda v: v["ev"] < 0 and v["old"] > 0 and v["r"] < 0),
        ("conflict_ev_below_minus_half_bb", lambda v: v["ev"] < -.5 and v["old"] > 0 and v["r"] < 0),
        ("conflict_ev_below_minus_half_bb_target_below_minus_001",
         lambda v: v["ev"] < -.5 and v["old"] > 0 and v["r"] < 0 and v["target"] < -.01),
        ("old_R_favors_fold_losing", lambda v: v["old"] < 0 and v["ev"] < 0),
    ]:
        group = [v for v in data if predicate(v)]
        neg = [v for v in group if v["target"] < 0]
        result = dict(rows=len(group),negative_target=len(neg))
        if group:
            result["mean_before_target_selection"] = {k:float(np.mean([v[k] for v in group]))
                                                      for k in ("ev","old","a","target","raw","after")}
        for field in ("raw","after"):
            result[field+"_positive"] = sum(v[field]>0 for v in neg)
            result[field+"_zero"] = sum(v[field]==0 for v in neg)
            result[field+"_negative"] = sum(v[field]<0 for v in neg)
        if neg:
            result["rate"] = result["raw_positive"]/len(neg)
            # Bootstrap public openings within each sealed fit. This interval does not
            # cover variation across training runs or uncertainty in shove-range EV.
            groups = {}
            for v in neg:
                bins = groups.setdefault(v["iteration"],{})
                bin_ = bins.setdefault(tuple(v["public"]),[0,0])
                bin_[0] += v["raw"]>0
                bin_[1] += 1
            rng = np.random.default_rng(20270112)
            counts = np.zeros((5000,2))
            for bins in groups.values():
                b = np.array(list(bins.values()))
                counts += rng.multinomial(len(b),np.full(len(b),1/len(b)),size=len(counts))@b
            result["openings_with_negative_target"] = sum(map(len,groups.values()))
            result["public_ci95"] = np.quantile(counts[:,0]/counts[:,1],[.025,.975]).tolist()
            result["mean_on_negative_target"] = {k:float(np.mean([v[k] for v in neg]))
                                                  for k in ("ev","old","a","target","raw","after")}
        results[name] = result
    return results


@torch.inference_mode()
def audit(root, destination):
    dev = configure_device("cpu",2)
    m = json.loads((root/"manifest.json").read_bytes())
    eq,pr = equity(20270108)
    records, by_fit, complete = [], {}, []
    for key, refs in sorted(m["shards"].items(),key=lambda x:int(x[0])):
        it = int(key)
        assert refs and len({v["Name"] for v in refs}) == len(refs)
        before = {a:load(root,m["weights"][str(it-1)],it-1,m["offset"],a,dev) for a in (1,2,3)}
        after = load(root,m["weights"][key],it,m["offset"],2,dev)
        fit = sampled_outputs(rows(root,refs,it,set()),before,after,eq,pr,dev)
        assert len({v["episode"] for v in fit}) == len(fit)
        for v in fit:
            v["iteration"] = it
        by_fit[key] = dict(shards=len(refs),counts=describe(fit))
        records.extend(fit)
        if len(refs)==480:
            complete.extend(fit)
        print(f"I{it}: {len(refs)} shards, {len(fit)} eligible A2 training rows",flush=True)
    destination.mkdir(parents=True,exist_ok=True)
    with (destination/"rows.jsonl").open("w") as f:
        for v in records:
            print(json.dumps(v,allow_nan=False),file=f)
    report = dict(run=m["run"],agent=2,opponents=[1,3],by_fit=by_fit,
                  pooled=describe(records),complete_fits=describe(complete))
    (destination/"result.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report["pooled"]["conflict_losing"],indent=2))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("artifacts",type=Path)
    p.add_argument("report",type=Path)
    args = p.parse_args()
    audit(args.artifacts,args.report)
