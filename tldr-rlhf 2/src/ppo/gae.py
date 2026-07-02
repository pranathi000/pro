"""Generalized Advantage Estimation. Derivation & intuition: docs/derivations/ppo.md.

WHY THIS EXISTS: REINFORCE's gradient uses raw returns — unbiased, unusable
variance. Subtracting a learned value baseline V(s) helps; bootstrapping from
V helps more but adds bias. GAE(lambda) is the dial between the extremes:
  lambda=1: pure Monte Carlo advantages (no bias from V, max variance)
  lambda=0: one-step TD (min variance, max bias from an imperfect V)
delta_t = r_t + gamma*V_{t+1} - V_t;  A_t = sum_k (gamma*lambda)^k delta_{t+k},
computed right-to-left in one reverse pass.

LANGUAGE-MODEL SPECIFICS:
  * "time" = response token positions; prompt tokens are not actions (the
    policy didn't choose them) — masks below zero them out of everything.
  * one episode = one response: no bootstrapping past the final token
    (episode ENDS; V beyond EOS is meaningless), handled by `mask` in the
    recursion, which also zeroes credit flowing THROUGH padding: without it,
    advantages leak across the padded tail of short responses — a silent
    corruption that whitening then smears over the whole batch.
  * gamma defaults to 1.0: responses are <=128 tokens, there is no
    time-preference story; discounting inside a sentence is cargo cult.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def compute_gae(rewards: torch.Tensor, values: torch.Tensor, mask: torch.Tensor,
                gamma: float = 1.0, lam: float = 0.95) -> tuple[torch.Tensor, torch.Tensor]:
    """rewards/values/mask [B, T] (response positions only are nonzero-masked)
    -> (advantages [B, T], returns [B, T]); returns = A + V are the value
    function's regression targets.

    no_grad: GAE consumes ROLLOUT-time values; gradients flow through the
    training-time value predictions in the loss, never through targets.
    """
    B, T = rewards.shape
    advantages = torch.zeros_like(rewards)
    running = torch.zeros(B, device=rewards.device)
    for t in reversed(range(T)):
        next_v = values[:, t + 1] * mask[:, t + 1] if t + 1 < T else torch.zeros(B, device=rewards.device)
        delta = rewards[:, t] + gamma * next_v - values[:, t]
        running = delta + gamma * lam * (mask[:, t + 1] if t + 1 < T else 0) * running
        advantages[:, t] = running * mask[:, t]
    return advantages, advantages + values * mask


def whiten(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Zero-mean/unit-var over REAL positions only (masked stats!). Stabilizes
    the surrogate's scale across batches so clip_range means the same thing
    all run. Small-batch warning (DESIGN.md 5.4): with few real tokens these
    statistics are noisy — batch sizing must keep token counts in the
    hundreds. Padding must not pollute the stats; hence the masked mean/var.
    """
    n = mask.sum().clamp(min=2)
    mean = (x * mask).sum() / n
    var = ((x - mean) ** 2 * mask).sum() / n
    return (x - mean) * torch.rsqrt(var + 1e-8) * mask
