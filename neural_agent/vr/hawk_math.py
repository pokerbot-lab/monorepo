"""Small, testable math used by the Hawk Mirror Ascent trainer."""
import torch


def masked_log_probs(probabilities, legal):
    return probabilities.clamp_min(1e-12).log().masked_fill(~legal, -torch.inf)


def mirror_target(probabilities, advantages, legal, eta, scale):
    logp = masked_log_probs(probabilities, legal)
    return torch.softmax(logp + eta * advantages / scale.clamp_min(1e-6), -1)


def br_target(advantages, legal, temperature):
    if temperature <= 0:
        raise ValueError("BR temperature must be positive")
    scale = advantages.std().clamp_min(1e-6)
    return torch.softmax(advantages.masked_fill(~legal, -torch.inf) / scale / temperature, -1)


def masked_cross_entropy(target, log_probs, legal):
    return -(target * log_probs.masked_fill(~legal, 0.0)).sum(1)


def policy_entropy(probabilities, legal):
    p = probabilities.masked_fill(~legal, 0.0)
    return -(p * p.clamp_min(1e-12).log() * legal).sum(1)


def age_weights(iterations, current):
    return ((iterations + 1.0) / (float(current) + 1.0)).pow(2)
