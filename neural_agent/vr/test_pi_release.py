import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch

from .dataset import Strategy
from .fit import Head, configure_device
from .pi_fit import paper_pi_errors, time_weights, train
from .pi_release import publish, verify
from .pi_replay import write_part
from .test_vr import sample_observation


class PiReleaseTest(unittest.TestCase):
    def test_paper_equation_is_sum_over_legal_actions_then_mean_over_rows(self):
        # Weights t/T squared = 1/4 and 1. Illegal values must not contribute.
        p=torch.tensor([[.75,.25,0],[.25,.25,.5]])
        s=torch.tensor([[.5,.5,9],[0,0,1.]])
        mask=torch.tensor([[True,True,False],[True,True,True]])
        w=time_weights(torch.tensor([39.,200.]),dict(offset=122,iteration=200,gamma=2))
        loss=paper_pi_errors(p,s,mask,w).mean()
        self.assertEqual(loss.item(),(.25*(.25**2+.25**2)+(.25**2+.25**2+.5**2))/2)

    def test_one_pooled_fit_resume_and_sealed_export(self):
        dev=configure_device("cpu",1)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            obs=sample_observation().SerializeToString()
            # Archive targets are deliberately invalid: their slots must never be used.
            rows={i:Strategy(obs,([0,1,0,0,0,0] if i%5<3 else [0]*6),200,1+i%5) for i in range(250)}
            write_part(p/"part",rows,sorted(rows),200,250,0,250,True,league=True,epoch=129)
            m=dict(format="vr-pi-corpus-v1",run="vr-fixture",iteration=200,seed=8,steps=24,batch=16,
                   offset=122,gamma=2,feature_epoch=129,epoch_seen=250,capacity=250,
                   validation_slots=32,plan_sha256="a"*64,rules={"fixture":True},
                   head=Head(32,1,64,1,100000,hand_features=True).descriptor(),
                   parts=[dict(path="part",sha256=hashlib.sha256((p/"part").read_bytes()).hexdigest())])
            manifest=p/"manifest.json"
            manifest.write_text(json.dumps(m))
            args=(16,8,dev)
            train(manifest,p/"one",None,24,*args)
            train(manifest,p/"two",None,8,*args)
            with self.assertRaises(ValueError):
                publish(manifest,p/"two",p/"release","vr-fixture",200)
            train(manifest,p/"two",None,24,*args,resume=True)
            a,b=[torch.load(p/name,weights_only=True) for name in ("one","two")]
            self.assertTrue(all(torch.equal(t,b["model"][k]) for k,t in a["model"].items()))
            self.assertEqual(a["validation"],b["validation"])
            info=publish(manifest,p/"two",p/"release","vr-fixture",200)
            self.assertEqual(info,verify(p/"release"))
            self.assertEqual(info["teachers"],[1,2,3])
            self.assertEqual(info["train_slots"],150-32)
            for t in ("1","2","3"):
                self.assertEqual(info["train_slots_by_teacher"][t]+info["validation"]["by_teacher"][t]["rows"],50)
            # Corrupt release must be rejected, including on an idempotent rerun.
            with (p/"release"/"model.pt").open("ab") as f:
                f.write(b"x")
            with self.assertRaises(ValueError):
                publish(manifest,p/"two",p/"release","vr-fixture",200)
