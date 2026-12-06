"""Read-only CPU river diagnostic on known failures and held-out board replacements."""
import argparse
import base64
import hashlib
import itertools
import json
import random
from pathlib import Path

import numpy as np
import torch

from ..proto.lab_pb2 import Observation
from .fit import configure_device
from .hand_features import HandFeatures
from .observations import collate


# Real HU river histories, I124; cards alone change in the held-out bank.
HISTORIES = (
    (19389, "CgcLDAQOFycJEigDAgQAMRwKFPwH4AOEB4QHAAAC3AvgAzwAAwAAAAAAwAeEBwIAAAAAGi0AAgAoHjwCAQAoFFACAgEUFGQAAQEUFHgCAQIAAHgAAQIAAHgCAgOEB4QH/AcgAygB"),
    (149121, "CgcGGAwWJzECEigDAgcACiAKFMQEpAOkA6QDAAAB3AuYB1AAAwD0A6QDAgAAAAAAAAAAGjUAAQAUCigBAQAUACgBAgEUFDwAAQEUFFABAgIUFGQAAgIoKIwBAQECKBSgAQECA6QDpAPEBCADKAE="),
    (150207, "CgcFFRMeIQ4LEikDAgwBFSQPHs8JjQLJBqsGAgIA3AuNAtIBHgMAAAAAAP0HyQYCAAAAABo/AgEAHg88AAEAHgA8AAEBAAA8AgEBAAA8AAICHh5aAgIClgGWAfABAAEClgF46AIAAgMeHoYDAgIDyQbJBs8JIAMoAQ=="),
)


def bank(seed):
    rng = random.Random(seed)
    labels = HandFeatures()
    result = []
    for ep, raw in HISTORIES:
        original = base64.b64decode(raw)
        result.append((f"observed_{ep}", original))
        obs = Observation.FromString(original)
        for _ in range(24):
            board = rng.sample(range(52), 5)
            hands = list(itertools.combinations(sorted(set(range(52))-set(board)), 2))
            c = np.array([list(h)+board for h in hands])
            # Label the diagnostic examples only. This enumeration is never a model input.
            f = labels(torch.from_numpy(c+1)).numpy()
            keys = np.argmax(f[:, 1:10], axis=1)
            for i in range(10,15):
                keys = 14*keys + f[:, i]
            cat = f[:, 1:10].argmax(1)
            groups = {"best_possible":keys==keys.max(), "one_pair":(cat==1)&(keys<keys.max()),
                      "nonbest_straight":(cat==4)&(keys<keys.max())}
            for group, mask in groups.items():
                ids = np.flatnonzero(mask).tolist()
                for j in rng.sample(ids, min(12,len(ids))):
                    v = c[j]
                    def permuted(p):
                        x = np.asarray(p)[v//13]*13 + v%13 + 1
                        return tuple(sorted(x[:2])) + tuple(sorted(x[2:5])) + tuple(x[5:])
                    obs.cards[:] = min(permuted(p) for p in itertools.permutations(range(4)))
                    result.append((group, obs.SerializeToString()))
    return result


@torch.inference_mode()
def evaluate(paths, seed):
    device = configure_device("cpu",2)
    data = bank(seed)
    h = hashlib.sha256()
    for g,b in data:
        h.update(g.encode()+len(b).to_bytes(4,"big")+b)
    report = dict(seed=seed,bank_sha256=h.hexdigest(),models=[])
    for path in paths:
        meta=json.loads((path/"manifest.json").read_bytes())
        weights=path/"model.pt"
        with weights.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=meta["sha256"]:
                raise ValueError("unsealed model")
        model=torch.jit.load(weights,map_location=device).eval()
        groups={}
        for i in range(0,len(data),64):
            batch=data[i:i+64]
            p=model(*collate([b for _,b in batch],device))
            for (g,_),v in zip(batch,p[:,0].tolist()):
                groups.setdefault(g,[]).append(v)
        report["models"].append(dict(sha256=meta["sha256"],iteration=meta["model"]["iteration"],
            agent=meta["model"]["agent"],groups={g:dict(rows=len(v),mean_fold=float(np.mean(v)),
            pure_fold=sum(x==1 for x in v)) for g,v in groups.items()}))
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths",type=Path,nargs="+")
    p.add_argument("--seed",type=int,default=20261226)
    a=p.parse_args()
    print(json.dumps(evaluate(a.paths,a.seed),allow_nan=False,indent=2))
