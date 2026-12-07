import unittest

import torch

from .networks import FeatureDecisionHead, canonical_hu_actor, hu_call_fraction
from .preflop_equity_input import EquityActor


class HUInputsTest(unittest.TestCase):
    def test_equity_projection_is_neutral_at_start_and_only_active_preflop(self):
        base = FeatureDecisionHead(32,1,64).eval()
        torch.nn.init.normal_(base.head[-1].weight)
        pilot = EquityActor(base,torch.full((53,53),0.4)).eval()
        g = torch.zeros(2,32)
        g[:,7],g[:,15],g[1,0] = 30,1500,1
        x = (torch.tensor([[2,7,0,0,0,0,0],[2,7,9,10,11,0,0]]),g,
             torch.zeros(2,0,6,dtype=torch.long),torch.zeros(2,0,dtype=torch.bool),
             torch.tensor([[True,True,False,False,False,False]]*2))
        with torch.no_grad():
            old = base(*x)
            torch.testing.assert_close(pilot(*x),old,rtol=0,atol=0)
            torch.nn.init.normal_(pilot.projection.weight)
            new = torch.jit.script(pilot)(*x)
            self.assertFalse(torch.allclose(new[0,:2],old[0,:2]))
            torch.testing.assert_close(new[1],old[1])

    def test_only_terminal_allin_call_with_a_refund_changes(self):
        # BB put in 30, SB shoved 980. BB can pay only another 490.
        g=torch.zeros(5,32)
        g[:,1],g[:,8]=2,1010
        s=g[:,16:28].reshape(-1,3,4)
        s[:,0]=torch.tensor([490,30,30,3])
        s[:,1]=torch.tensor([0,980,980,2])
        s[1,0,0],s[1,1,1],g[1,8]=980,520,550  # opponent is covered
        g[2,1],s[2,2,3]=3,1   # 3-max followed by a fold
        s[3,1,3]=3             # opponent has chips
        legal=torch.zeros(5,6,dtype=torch.bool)
        legal[:,:2]=True
        legal[4,5]=True
        add=torch.zeros(5,6)
        add[:,1]=490
        old=add/(g[:,8:9]+add)
        new=hu_call_fraction(g,s,torch.zeros(5,dtype=torch.long),add,legal)
        self.assertAlmostEqual(new[0,1].item(),490/1040,places=7)
        self.assertTrue(torch.equal(old[1:],new[1:]))
        self.assertTrue(torch.equal(old[:,2:],new[:,2:]))

    def test_mirrored_hu_is_identical_including_history_and_scripted_policy_inputs(self):
        g=torch.zeros(2,32)
        g[:,1],g[:,7],g[:,15]=2,30,1500
        g[:,16:20]=torch.tensor([490,30,30,3])
        g[0,20:24]=g[1,24:28]=torch.tensor([0,980,980,2])
        g[0,12:15],g[1,12:15]=torch.tensor([1,1,0]),torch.tensor([2,2,0])
        events=torch.tensor([[[1,2,0,980,965,1010]],[[2,2,0,980,965,1010]]])
        cg,ce=canonical_hu_actor(g,events)
        self.assertTrue(torch.equal(cg[0],cg[1]) and torch.equal(ce[0],ce[1]))
        three=g.clone()
        three[:,1]=3
        self.assertTrue(torch.equal(canonical_hu_actor(three,events)[0],three))
        self.assertTrue(torch.equal(canonical_hu_actor(three,events)[1],events))
        model=FeatureDecisionHead(32,1,64).eval()
        torch.nn.init.normal_(model.head[-1].weight)   # avoid a vacuous zero-head test
        model.canonical_hu=True
        jit=torch.jit.script(model)
        x=(torch.tensor([[2,7,0,0,0,0,0]]*2),g,events,torch.zeros(2,1,dtype=torch.bool),
           torch.tensor([[True,True,False,False,False,False]]*2))
        # Compare the same physical batch lane (GEMM rounding may differ across lanes).
        with torch.no_grad():
            y0=jit(*(v[:1].contiguous() for v in x))
            y1=jit(*(v[1:].contiguous() for v in x))
        torch.testing.assert_close(y0,y1,rtol=0,atol=0)
