import hashlib
import itertools
import json
from pathlib import Path
import random
import tempfile
import unittest
from collections import Counter

import torch

from .hand_features import HandFeatures, FEATURES
from .networks import FeaturePolicyHead
from .test_vr import sample_observation
from .fit import Head
from .dataset import Strategy
from .pi_replay import write_part, load_recent
from .pi_fit import train
from .migration import migrate_actor


def five(cards):
    hist = Counter((c-1) % 13 + 1 for c in cards)
    v, k = zip(*sorted(((n, r) for r, n in hist.items()), reverse=True))
    wheel = set(k) == {1, 2, 3, 4, 13}
    straight = len(k) == 5 and (wheel or max(k)-min(k) == 4)
    flush = len({(c-1)//13 for c in cards}) == 1
    if straight and flush:
        return (8, 4 if wheel else max(k))
    if v == (4, 1):
        return (7, *k)
    if v == (3, 2):
        return (6, *k)
    if flush:
        return (5, *k)
    if straight:
        return (4, 4 if wheel else max(k))
    return ({(3, 1, 1): 3, (2, 2, 1): 2, (2, 1, 1, 1): 1, (1, 1, 1, 1, 1): 0}[v], *k)


class FeaturesTest(unittest.TestCase):
    def test_migration_preserves_outputs_moments_and_learns_new_branch(self):
        from .fit import save_head, load_head
        from .test_one_pass import spec
        from .observations import collate
        from dataclasses import replace
        torch.manual_seed(120)
        torch.set_num_threads(1)
        dev=torch.device("cpu")
        x=sample_observation([])
        x.cards[:]=[11,12,4,14,23,39,9]
        batch=collate([x.SerializeToString()],dev)
        cfg=spec("R")
        pre,_=cfg.architecture.build("R",dev)
        opt=torch.optim.AdamW(pre.parameters(),lr=cfg.learning_rate,**cfg.adamw.args(),foreach=False,fused=False)
        for _ in range(2):
            opt.zero_grad()
            pre(*batch).sum().backward()
            opt.step()
        arch=replace(cfg.architecture,hand_features=True)
        with tempfile.TemporaryDirectory() as d:
            src,dst=Path(d)/"parent.pt",Path(d)/"new.pt"
            save_head(src,pre,cfg,opt)
            migrate_actor(src,dst,"R",1,cfg.architecture,arch,2,cfg.learning_rate,cfg.adamw)
            after=load_head(dst,"R",1,arch,dev).requires_grad_(True)
            expected=pre(*batch)
            torch.testing.assert_close(after(*batch),expected,rtol=0,atol=0)
            opt2=torch.optim.AdamW(after.parameters(),lr=cfg.learning_rate,**cfg.adamw.args())
            opt2.load_state_dict(torch.load(dst,weights_only=True)["adamw"])
            for name,p in pre.named_parameters():
                for k,v in opt.state[p].items():
                    self.assertTrue(torch.equal(v,opt2.state[dict(after.named_parameters())[name]][k]))
            after(*batch).sum().backward()
            self.assertGreater(float(after.feature_projection.weight.grad.norm()),0.)

    def test_exact_ranks_and_export_on_visible_cards(self):
        torch.set_num_threads(1)
        rng = random.Random(122)
        cards = [[c if i < n else 0 for i,c in enumerate(rng.sample(range(1,53),7))]
                 for n in (2,5,6,7) for _ in range(600)]
        cards += [[13,1,2,3,4,0,0], [1,14,27,2,15,28,5], [1,14,27,40,52,51,50]]
        x = torch.tensor(cards)
        f = HandFeatures()
        y = f(x)
        self.assertTrue(torch.equal(y,torch.jit.script(f)(x)))
        # All suit labels are interchangeable.
        self.assertTrue(torch.equal(y,f(torch.where(x>0, ((x-1+13)%52)+1, 0))))
        for row, vals in zip(cards, y.tolist()):
            for ids, block in ((row,vals[:15]),(row[2:], vals[15:30])):
                ids = [c for c in ids if c]
                if len(ids)<5:
                    self.assertFalse(any(block))
                    continue
                cat,*ranks=max(five(c) for c in itertools.combinations(ids,5))
                self.assertEqual(block,[1]+[int(i==cat) for i in range(9)]+ranks+[0]*(5-len(ranks)))

    def test_manual_pi_feature_epoch_and_exact_resume(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            x = sample_observation([])
            target = tuple(float(i==1) for i in range(6))
            rows = {i:Strategy(x.SerializeToString(),target,130,1+i%3) for i in range(15)}
            part = root/"part"
            write_part(part,rows,sorted(rows),130,100,0,15,False,league=True,epoch=130)
            with self.assertRaises(ValueError):
                load_recent([part],100,15,130,epoch=131)
            with self.assertRaises(ValueError):
                load_recent([part],100,15,130)
            head = Head(32,1,64,1,100000,hand_features=True)
            manifest=root/"manifest"
            manifest.write_text(json.dumps(dict(feature_epoch=130,offset=122,gamma=2,capacity=100,epoch_seen=15,iteration=130,
                head=head.descriptor(),parts=[dict(path="part",sha256=hashlib.sha256(part.read_bytes()).hexdigest())])))
            args=(4,9,torch.device("cpu"))
            train(manifest,root/"a",1,3,*args)
            train(manifest,root/"b",1,1,*args)
            train(manifest,root/"b",1,3,*args,resume=True)
            a,b=[torch.load(root/p,weights_only=True)["model"] for p in ("a","b")]
            self.assertTrue(all(torch.equal(a[k],b[k]) for k in a))
            m = FeaturePolicyHead(32,1,64)
            m.load_state_dict(b)
            from .observations import collate
            batch=collate([x.SerializeToString()],torch.device("cpu"))
            pr=torch.jit.script(m)(*batch)
            self.assertEqual(float(pr.masked_select(~batch[-1]).sum()),0)
            self.assertAlmostEqual(float(pr.sum()),1,places=6)
