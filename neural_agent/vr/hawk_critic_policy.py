"""Export a greedy policy from a trained advantage critic: softmax(A/tau).

AWR multiplies the base policy by exp(A/tau), so an action the base almost
never takes stays almost impossible even when it is clearly profitable. This
turns the critic into a policy directly, without the base-policy anchor.
"""
import argparse
import json

import torch

from .value_critic import AdvantageCritic


class CriticPolicy(AdvantageCritic):
    def __init__(self, tau: float):
        super().__init__()
        self.tau = tau

    def forward(self, cards, g, events, padding, legal):
        logits = self.feature_logits(cards, g, events, padding, legal, self.features(cards))
        return (logits / self.tau).masked_fill(~legal, -torch.inf).softmax(-1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("critic")
    p.add_argument("out")
    p.add_argument("--tau", type=float, default=0.03)
    a = p.parse_args(argv)
    source = torch.jit.load(a.critic, map_location="cpu")
    policy = CriticPolicy(a.tau)
    missing, unexpected = policy.load_state_dict(source.state_dict(), strict=False)
    policy.eval()
    scripted = torch.jit.script(policy)
    torch.jit.save(scripted, a.out)
    print(json.dumps({"saved": a.out, "tau": a.tau, "missing": len(missing), "unexpected": len(unexpected)}))


if __name__ == "__main__":
    main()
