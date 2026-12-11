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


def regret_target(advantages, legal):
    pos = advantages.clamp_min(0).masked_fill(~legal, 0.0)
    total = pos.sum(1, keepdim=True)
    uniform = legal.float() / legal.float().sum(1, keepdim=True).clamp_min(1.0)
    return torch.where(total > 0, pos / total.clamp_min(1e-12), uniform)


def awr_target(base_probabilities, advantages, legal, tau, clip=0.15):
    if tau <= 0:
        raise ValueError("AWR tau must be positive")
    logp = base_probabilities.clamp_min(1e-12).log().masked_fill(~legal, -torch.inf)
    return torch.softmax(logp + advantages.clamp(-clip, clip) / tau, -1)


def rnad_target(probabilities, advantages, legal, eta, scale, reg_probabilities, eta_reg,
                parent_probabilities=None, eta_step=0.0):
    """R-NaD step with a double anchor: to pi_reg and to the previous iterate.

    The step term (log pi_k - log pi_{k-1}) is what keeps the update small and
    stable; the V9 reference used eta_reg 0.012-0.022 and eta_step 0.014-0.024.
    """
    logp = masked_log_probs(probabilities, legal)
    logr = masked_log_probs(reg_probabilities, legal)
    anchor = torch.where(legal, logp - logr, torch.zeros_like(logp))
    extra = torch.zeros_like(logp)
    if parent_probabilities is not None and eta_step > 0:
        logprev = masked_log_probs(parent_probabilities, legal)
        step = torch.where(legal, logp - logprev, torch.zeros_like(logp))
        extra = -eta_step * step
    return torch.softmax(logp + eta * advantages / scale.clamp_min(1e-6) - eta_reg * anchor + extra, -1)


def masked_cross_entropy(target, log_probs, legal):
    return -(target * log_probs.masked_fill(~legal, 0.0)).sum(1)


def policy_entropy(probabilities, legal):
    p = probabilities.masked_fill(~legal, 0.0)
    return -(p * p.clamp_min(1e-12).log() * legal).sum(1)


def age_weights(iterations, current):
    return ((iterations + 1.0) / (float(current) + 1.0)).pow(2)
