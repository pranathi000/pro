"""DPO loss. Derivation: docs/derivations/dpo.md. One-paragraph version:

The KL-constrained RLHF objective max E[r] - beta*KL(pi||pi_ref) has the
closed-form optimum pi*(y|x) ∝ pi_ref(y|x) exp(r(x,y)/beta). Invert it:
r(x,y) = beta*log(pi(y|x)/pi_ref(y|x)) + beta*log Z(x). Substitute into
Bradley-Terry — the intractable Z(x) CANCELS because BT only sees reward
differences of two completions of the SAME prompt. What remains is a
supervised loss whose "reward" is implicit in the policy itself:

  L = -log sigmoid( beta * [ (logpi_c - logref_c) - (logpi_r - logref_r) ] )

PURE FUNCTION on purpose: four tensors in, loss out. No model objects, no
tokenization — so tests/test_dpo_loss.py can verify it against numbers
worked out by hand (DESIGN.md M3.1).

All four inputs are SUMS of completion-token logprobs (sequence_logprob in
common/logprobs.py). Sums, not means — see that function's docstring and
risk R6.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def dpo_loss(policy_chosen_logps: torch.Tensor, policy_rejected_logps: torch.Tensor,
             ref_chosen_logps: torch.Tensor, ref_rejected_logps: torch.Tensor,
             beta: float) -> tuple[torch.Tensor, dict]:
    """All inputs [B]; returns (scalar loss, metrics).

    beta: how strongly implicit rewards are penalized for straying from the
    reference. Low beta => big allowed drift (degeneration risk); high beta
    => barely moves. Same role as PPO's KL coefficient, enforced implicitly.

    Metrics (each diagnoses a documented pathology, DESIGN.md 5.3):
      implicit rewards   beta*(logpi - logref) per side — margins should rise;
      accuracy           margin > 0 fraction (comparable to the RM's number!);
      chosen/rejected logps — logged SEPARATELY: the famous phenomenon where
      BOTH fall (rejected faster) is invisible if you only log the margin.
    """
    chosen_rw = beta * (policy_chosen_logps - ref_chosen_logps)      # [B]
    rejected_rw = beta * (policy_rejected_logps - ref_rejected_logps)  # [B]
    margin = chosen_rw - rejected_rw
    loss = -F.logsigmoid(margin).mean()

    with torch.no_grad():
        metrics = {
            "implicit_margin": margin.mean().item(),
            "implicit_accuracy": (margin > 0).float().mean().item(),
            "chosen_reward": chosen_rw.mean().item(),
            "rejected_reward": rejected_rw.mean().item(),
            "policy_chosen_logp": policy_chosen_logps.mean().item(),
            "policy_rejected_logp": policy_rejected_logps.mean().item(),
        }
    return loss, metrics
