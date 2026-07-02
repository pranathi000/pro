"""PPO losses: clipped surrogate + clipped value loss + entropy diagnostics.

THE CLIPPED SURROGATE, mechanically:
  ratio_t = exp(logpi_new(a_t) - logpi_old(a_t))     — importance weight
  L = -min(ratio*A, clip(ratio, 1-eps, 1+eps)*A)     — pessimistic bound
Clipping removes the INCENTIVE to move the ratio outside [1-eps, 1+eps]
(gradient hits zero there when that direction would improve the objective) —
a cheap trust region without TRPO's second-order machinery. It does NOT
constrain the policy hard; big updates can still drift — which is why the KL
penalty lives in the REWARDS (rollout.py), not here. Two mechanisms, two
jobs: clip = per-update stability; KL = global stay-near-the-reference.

Numerical guard: ratio via exp(clamped log-diff) — exp(88) overflows fp32;
a single garbage logprob would otherwise poison the whole batch.
"""

from __future__ import annotations

import torch


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (x * mask).sum() / mask.sum().clamp(min=1)


def ppo_policy_loss(new_logprobs: torch.Tensor, old_logprobs: torch.Tensor,
                    advantages: torch.Tensor, mask: torch.Tensor,
                    clip_range: float = 0.2) -> tuple[torch.Tensor, dict]:
    """All inputs [B, T] aligned on response positions (mask=1 there).

    Diagnostics logged every step (each detects a documented pathology):
      clip_frac  — fraction of tokens clipped; ~0 forever = LR too small or
                   a ratio bug; >0.5 = updates far too big.
      approx_kl  — mean(old - new logprob) ~ KL(old||new) per token; the
                   PER-UPDATE drift (distinct from the reference-KL in rewards).
                   Spiking => reduce ppo_epochs or LR.
    """
    log_ratio = (new_logprobs - old_logprobs).clamp(-20, 20)
    ratio = log_ratio.exp()                                      # [B, T]
    unclipped = ratio * advantages
    clipped = ratio.clamp(1 - clip_range, 1 + clip_range) * advantages
    loss = -masked_mean(torch.min(unclipped, clipped), mask)
    with torch.no_grad():
        metrics = {
            "clip_frac": masked_mean(((ratio - 1).abs() > clip_range).float(), mask).item(),
            "approx_kl": masked_mean(-log_ratio, mask).item(),
            "ratio_mean": masked_mean(ratio, mask).item(),
        }
    return loss, metrics


def ppo_value_loss(new_values: torch.Tensor, old_values: torch.Tensor,
                   returns: torch.Tensor, mask: torch.Tensor,
                   clip_range: float = 0.2) -> tuple[torch.Tensor, dict]:
    """Clipped value loss (the standard PPO2 recipe): the value target can
    shift a lot between ppo_epochs over the same rollout; clipping the value
    PREDICTION's movement (relative to rollout-time values) stops the critic
    chasing its own tail (risk R9: value collapse).

    explained_variance: 1 = perfect critic, 0 = useless, <0 = worse than
    predicting the mean — the canonical "is my value function alive" gauge.
    """
    clipped = old_values + (new_values - old_values).clamp(-clip_range, clip_range)
    loss = 0.5 * masked_mean(torch.max((new_values - returns) ** 2,
                                       (clipped - returns) ** 2), mask)
    with torch.no_grad():
        var_ret = (returns * mask).var()
        ev = 1 - ((returns - new_values) * mask).var() / var_ret.clamp(min=1e-8)
        metrics = {"value_loss": loss.item(), "explained_variance": ev.item()}
    return loss, metrics


def entropy_from_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean per-token entropy over response positions. Logged, not optimized:
    entropy collapapse -> deterministic repetition is diagnosed here.
    H = logsumexp(z) - sum(softmax(z)*z), the numerically stable identity."""
    pd = torch.nn.functional.softmax(logits, dim=-1)
    ent = torch.logsumexp(logits, dim=-1) - (pd * logits).sum(-1)   # [B, T]
    return masked_mean(ent, mask)
