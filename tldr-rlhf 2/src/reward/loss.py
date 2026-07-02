"""Bradley-Terry loss. Full derivation: docs/derivations/bradley_terry.md.

The model: P(A preferred over B) = sigmoid(r_A - r_B).
Maximum likelihood on human choices => minimize -log sigmoid(r_chosen - r_rejected).

Properties worth knowing cold:
  * Only DIFFERENCES of rewards are identified — add a constant to every
    reward and the loss is unchanged. (Why PPO later whitens/normalizes
    rewards rather than trusting their absolute scale.)
  * At r_c == r_r the loss is log 2 ≈ 0.693 — the init sanity value.
  * F.logsigmoid, never log(sigmoid(x)): sigmoid saturates to 0/1 in floating
    point and its log becomes -inf/0; logsigmoid is the numerically stable
    fused form (same reason log_softmax exists).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def bradley_terry_loss(chosen_rewards: torch.Tensor,
                       rejected_rewards: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """chosen_rewards/rejected_rewards [B] -> (scalar loss, metrics dict).

    Metrics logged alongside the loss because each diagnoses something:
      accuracy — fraction of pairs ranked correctly (the headline number,
                 ceiling ~70% on this dataset = annotator agreement);
      margin   — mean(r_c - r_r), rising margin with flat accuracy is the
                 overfitting signature (confidence up, ranking not).
    """
    margin = chosen_rewards - rejected_rewards                    # [B]
    loss = -F.logsigmoid(margin).mean()
    with torch.no_grad():
        metrics = {"accuracy": (margin > 0).float().mean().item(),
                   "margin": margin.mean().item()}
    return loss, metrics
