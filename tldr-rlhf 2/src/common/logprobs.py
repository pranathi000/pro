"""Per-token log-probabilities — the single most bug-prone tensor op in RLHF.

THE OFF-BY-ONE, once and for all (DESIGN.md risk R2):
A causal LM's logits at position t are its prediction FOR position t+1.
So the log-probability of token input_ids[:, t] (t >= 1) lives at
log_softmax(logits[:, t-1]). Nothing at any position predicts token 0.

  logits [B, T, V] --drop last--> [B, T-1, V]   (predictions for tokens 1..T-1)
  labels = input_ids[:, 1:]       [B, T-1]      (the tokens actually there)
  gather -> per-token logprobs    [B, T-1]

EVERY consumer (SFT eval, DPO, PPO) calls these functions. Nobody computes
logprobs inline, ever — that rule is how a fixed bug stays fixed.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def per_token_logprobs(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    """log p(token_t | tokens_<t) for t = 1..T-1.

    In:  logits [B, T, V] (float), input_ids [B, T] (long)
    Out: [B, T-1] — position j holds log p(input_ids[:, j+1] | prefix).

    log_softmax (not softmax->log): mathematically identical, numerically not.
    softmax can underflow small probabilities to exactly 0.0 in fp16/fp32 and
    log(0) = -inf; log_softmax uses the max-subtraction trick internally.

    gather: batched indexed selection. out[b, j] = logp[b, j, index[b, j]].
    NumPy intuition: logp[np.arange(B)[:,None], np.arange(T-1), labels].
    The unsqueeze(-1)/squeeze(-1) dance exists because gather requires the
    index tensor to have the same rank as the source.
    """
    logp = F.log_softmax(logits[:, :-1, :], dim=-1)      # [B, T-1, V]
    labels = input_ids[:, 1:].unsqueeze(-1)              # [B, T-1, 1]
    return torch.gather(logp, dim=-1, index=labels).squeeze(-1)  # [B, T-1]


def shift_mask(mask: torch.Tensor) -> torch.Tensor:
    """Align a [B, T] token-level mask with [B, T-1] per-token logprobs.

    per_token_logprobs[:, j] scores token j+1, so the mask entry that says
    "is token j+1 a completion token?" is mask[:, j+1] — i.e. drop column 0.
    Applying an UNSHIFTED mask silently includes the last prompt token's
    prediction and excludes the final completion token: the two most common
    DPO implementations bugs in one line. Centralized so it happens once.
    """
    return mask[:, 1:]


def sequence_logprob(logits: torch.Tensor, input_ids: torch.Tensor,
                     completion_mask: torch.Tensor) -> torch.Tensor:
    """SUM of completion-token logprobs per sequence: log p(completion|prompt).

    In:  logits [B, T, V]; input_ids [B, T]; completion_mask [B, T]
         (1 on completion tokens incl. EOS — built by the data collates).
    Out: [B]

    SUM, not mean (DESIGN.md risk R6): DPO's derivation is in terms of
    log pi(y|x) = sum_t log pi(y_t|...). Averaging rescales each sequence by
    1/len — beta's meaning then depends on length and the beta sweep becomes
    uninterpretable. tests/test_dpo_loss.py uses unequal lengths so that a
    mean-based implementation FAILS the hand-computed example.
    """
    tok = per_token_logprobs(logits, input_ids)          # [B, T-1]
    m = shift_mask(completion_mask).to(tok.dtype)        # [B, T-1]
    return (tok * m).sum(dim=-1)                         # [B]
