import io
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from .buffers import load_buffers, save_buffers
from .dataset import Strategy, Transition
from .fit import Fit, configure_device, load_adamw, load_head, save_head
from .observations import collate
from .pi_replay import PolicyRows, load_recent, write_part
from .test_one_pass import CPU, SMALL, STRATEGY, critic_replay, observations, spec


class Fixed(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.register_buffer("value", torch.tensor(value))

    def forward(self, *batch):
        return self.value.expand(len(batch[0]), 6)


class TestLeague(unittest.TestCase):
    def test_warm_critic_is_exact_and_targets_next_identity(self):
        configure_device("cpu", 1)
        torch.manual_seed(612)
        old = SMALL.build("Q", CPU)[0].eval().requires_grad_(False)
        with torch.no_grad():
            old.head[-1].weight.normal_(std=.05)
        a, b, c = raw = list(observations(3))
        lineup = 1 | (2 << 3) | (5 << 6)
        actors = [0, 0, 0]
        replay = critic_replay(raw)
        replay.q.rows = [Transition(a, 0, 1, 0., a, a, 1, lineup),
                         Transition(b, 0, 1, 0., b, b, 2, lineup),
                         Transition(c, 0, 1, -.4, b"", b"", 0, lineup)]
        shape = replace(SMALL, lineup=True)
        options = replace(spec("Q", 2, 4, shape), league_offset=122)
        frozen = {"Q": old}
        clocks = dict(zip(range(1,6), (124,124,124,51,101)))
        for i in clocks:
            frozen[f"R:{i}"] = Fixed([0.,0.,0.,0.,0.,0.]).eval()
            frozen[f"r:{i}"] = Fixed([0.,1.,0.,0.,0.,0.] if i != 5 else [0.,0.,1.,0.,0.,0.]).eval()
        fit = Fit(options, CPU, replay, frozen, policy_clocks=clocks)
        batch = collate(raw, CPU, relative_actors=actors)
        inputs = (*batch,torch.tensor([lineup]*3))
        with torch.inference_mode():
            for model in (fit.model.eval(),fit.target_q):
                for key, tensor in old.state_dict().items():
                    torch.testing.assert_close(tensor, model.state_dict()[key], atol=0, rtol=0)
                torch.testing.assert_close(old(*batch),model(*inputs),atol=1e-6,rtol=0)
        target = fit.target_q
        fit.target_q = Fixed([0.,.25,.5,0.,0.,0.]).eval()
        torch.testing.assert_close(fit._critic_targets(replay.q.rows),torch.tensor([.25,.5,-.4]))
        fit.target_q = target
        fit.advance()
        cp = io.BytesIO()
        fit.checkpoint(cp)
        cp.seek(0)
        continued = Fit(options, CPU, replay, frozen, policy_clocks=clocks)
        continued.restore(cp,1)
        self.assertEqual(fit.advance(),continued.advance())
        self.assertGreater(torch.count_nonzero(fit.model.roster_projection.weight).item(),0)
        for x,y in zip(fit.model.state_dict().values(), continued.model.state_dict().values()):
            torch.testing.assert_close(x,y,atol=0,rtol=0)
        buf = io.BytesIO()
        save_head(buf,fit.model,fit.spec,fit.optimizer)
        buf.seek(0)
        frozen["Q"] = load_head(buf,"Q",1,shape,CPU)
        next_spec = replace(options,iteration=2,carry_adam=True,carried_steps=2)
        buf.seek(0)
        next_fit = Fit(next_spec,CPU,replay,frozen,load_adamw(buf,next_spec),policy_clocks=clocks)
        self.assertEqual(next_fit.adam_steps(),2)

    def test_roster_and_teacher_survive_storage(self):
        raw = list(observations(7))
        lineup = 2 | (4 << 6)
        replay = critic_replay(raw)
        replay.iteration = 1
        replay.q.rows = [replace(x, lineup=lineup) for x in replay.q.rows]
        with TemporaryDirectory() as d:
            q = Path(d,"q.parquet")
            save_buffers(q,replay,league=True)
            back = load_buffers(q,1,(7,1),("q",),league=True)
            self.assertEqual([x.lineup for x in back.q.rows],[lineup]*7)
            with self.assertRaises(ValueError):
                load_buffers(q,1,(7,1))
            p = Path(d,"pi.parquet")
            teachers = (1,1,1,2,3,4,5)
            rows = [Strategy(o,STRATEGY,1,teacher) for o,teacher in zip(raw,teachers)]
            write_part(p,rows,range(7),1,7,0,7,True,league=True)
            recovered = load_recent((p,),7,7,1)
            self.assertEqual(list(recovered.teacher),list(teachers))
            policy = PolicyRows([],recovered,0,7)
            self.assertAlmostEqual(sum(policy.correction(i) for i in range(5)),6.3)
            self.assertAlmostEqual(sum(policy.correction(i) for i in range(5,7)),.7)
            self.assertAlmostEqual(sum(policy.correction(i) for i in range(3)),policy.correction(3))
