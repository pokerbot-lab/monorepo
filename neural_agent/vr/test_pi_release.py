import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch

from .dataset import Strategy
from .fit import Head, configure_device
from .pi_fit import paper_pi_errors, train
from .pi_release import publish, verify
from .pi_replay import write_part
from .test_vr import sample_observation


class PiReleaseTest(unittest.TestCase):
    def test_paper_equation_is_sum_over_legal_actions_then_mean_over_rows(self):
        p=torch.tensor([[.75,.25,0],[.25,.25,.5]])
        s=torch.tensor([[.5,.5,9],[0,0,1.]])
        mask=torch.tensor([[True,True,False],[True,True,True]])
        w=torch.tensor([.25,1.])
        self.assertEqual(paper_pi_errors(p,s,mask,w).mean().item(),
                         (.25*(.25**2+.25**2)+(.25**2+.25**2+.5**2))/2)

    def test_one_pooled_ce_pass_resume_and_sealed_export(self):
        dev=configure_device("cpu",1)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            # 250 unique observation groups; archives 4/5 are deliberately invalid.
            rows={}
            for i in range(250):
                x=sample_observation((i%3,i%3,i%4,i,i%7,i))
                target=([0,0,1,0,0,0] if i%5<3 else [0]*6)
                rows[i]=Strategy(x.SerializeToString(),target,200,1+i%5)
            write_part(p/"part",rows,sorted(rows),200,250,0,250,True,league=True,epoch=129)
            m=dict(format="vr-pi-corpus-v1",run="vr-fixture",iteration=200,seed=8,steps=5000,batch=4,
                   offset=122,gamma=2,feature_epoch=129,epoch_seen=250,capacity=250,
                   validation_slots=4,plan_sha256="a"*64,rules={"fixture":True},
                   head=Head(32,1,64,1,100000,hand_features=True).descriptor(),
                   parts=[dict(path="part",sha256=hashlib.sha256((p/"part").read_bytes()).hexdigest())])
            manifest=p/"manifest.json"
            manifest.write_text(json.dumps(m))
            args=(4,8,dev)
            # CE, Adam 1e-3, one shuffled pass without replacement.
            train(manifest,p/"one",None,0,*args,loss="ce",one_pass=True,microbatch=4)
            train(manifest,p/"two",None,0,*args,loss="ce",one_pass=True,microbatch=4)
            a,b=[torch.load(p/name,weights_only=True) for name in ("one","two")]
            self.assertEqual(a["step"],b["step"])
            self.assertTrue(all(torch.equal(t,b["model"][k]) for k,t in a["model"].items()))
            self.assertEqual(a["validation"],b["validation"])
            train(manifest,p/"resume",None,0,*args,loss="ce",one_pass=True,microbatch=4,epochs=1)
            train(manifest,p/"resume",None,0,*args,loss="ce",one_pass=True,microbatch=4,epochs=2,resume=True)
            resumed=torch.load(p/"resume",weights_only=True)
            self.assertEqual((resumed["epoch"],resumed["step_in_epoch"]),(2,resumed["steps_per_epoch"]))
            self.assertEqual(resumed["step"],2*resumed["steps_per_epoch"])
            info=publish(manifest,p/"one",p/"release","vr-fixture",200)
            self.assertEqual(info,verify(p/"release"))
            self.assertEqual(info["teachers"],[1,2,3])
            self.assertEqual(info["loss"],"time-weighted-legal-cross-entropy")
            self.assertEqual(info["steps"],a["step"])
            self.assertEqual(info["train_slots"],150-a["validation_rows"])
            for t in ("1","2","3"):
                self.assertEqual(info["train_slots_by_teacher"][t]+info["validation"]["by_teacher"][t]["rows"],50)
            with self.assertRaises(ValueError):
                publish(manifest,p/"two",p/"release","other-run",200)
            # Corrupt release must be rejected, including on an idempotent rerun.
            with (p/"release"/"model.pt").open("ab") as f:
                f.write(b"x")
            with self.assertRaises(ValueError):
                publish(manifest,p/"one",p/"release","vr-fixture",200)
