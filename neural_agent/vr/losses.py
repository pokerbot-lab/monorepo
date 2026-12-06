"""Detached, hand-local learning targets for VR-DeepPDCFR+."""

import math

import torch


def cumulative_target(previous, advantages, legal, iteration, alpha):
    if iteration < 1 or alpha <= 0 or not math.isfinite(alpha):
        raise ValueError("invalid PDCFR+ discount")
    discount = 0.0 if iteration == 1 else 1.0 / (1.0 + (iteration - 1) ** -alpha)
    return (previous.detach().float().clamp_min(0) * discount
            + advantages.detach().float()).masked_fill(~legal, 0)


def predictive_policy(previous, immediate, legal, iteration, alpha):
    return match_signed_scores(predictive_scores(previous, immediate, legal, iteration, alpha), legal)


def match_signed_scores(scores: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    best = scores.masked_fill(~legal, -torch.inf).amax(-1, keepdim=True)
    positive = scores.clamp_min(0) / torch.where(best > 0, best, 1.0)
    total = positive.sum(-1, keepdim=True)
    maxima = legal & scores.eq(best)
    fallback = maxima / maxima.sum(-1, keepdim=True).clamp_min(1)
    return torch.where(total > 0, positive / total.clamp_min(1), fallback).float()


def predictive_scores(previous, immediate, legal, iteration, alpha):
    if iteration < 1 or alpha <= 0 or not math.isfinite(alpha):
        raise ValueError("invalid predictive discount")
    d = 0. if iteration == 1 else 1. / (1. + (iteration - 1) ** -alpha)
    return (previous.detach().double().clamp_min(0) * d
            + immediate.detach().double()).masked_fill(~legal, 0)


def advantage_loss(outputs, target, legal, multiplicity=None, normalizer=None):
    """Weighted deduplication can preserve the original row-level objective."""
    masked = (outputs.float() - target.detach().float()).masked_fill(~legal, 0)
    errors = masked.square().sum(-1)
    if multiplicity is not None:
        if normalizer is None or normalizer <= 0:
            raise ValueError("weighted targets require the fit-wide mean multiplicity")
        errors = errors * (multiplicity.detach() / normalizer)
    return errors.mean()


def critic_target(rewards, done, next_values, next_policy, next_legal):
    # Even padded/non-finite Q values from terminal rows cannot enter TD.
    continuation_mask = (~done[:, None]) & next_legal
    probs = next_policy.detach().float().masked_fill(~continuation_mask, 0)
    q = next_values.detach().float().masked_fill(~continuation_mask, 0)
    return rewards.detach().float() + (q * probs).sum(-1)


def critic_loss(values, chosen, target):
    predictions = values.float().gather(1, chosen[:, None]).squeeze(1)
    return (predictions - target.detach().float()).square().mean()


def average_policy_loss(logits, labels, legal, source_iteration, iteration, gamma, multiplicity=None):
    if iteration < 1 or not math.isfinite(gamma) or gamma <= 0:
        raise ValueError("invalid average-strategy weight")
    prob = logits.float().masked_fill(~legal, -torch.inf).softmax(-1)
    target = labels.detach().float()
    weight = (source_iteration.detach().float() / iteration).pow(gamma)
    if multiplicity is not None:
        weight = weight * multiplicity.detach().float()
    return ((prob - target).square().sum(-1) * weight).mean()
