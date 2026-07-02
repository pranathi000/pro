"""Rollout phase: generate -> score -> package everything PPO training needs.

THE THREE RESIDENT MODELS (DESIGN.md D1 — why 124M):
  policy+value (trained), frozen SFT reference (KL anchor), reward scorer.

WHY OLD LOGPROBS COME FROM A RE-FORWARD, NOT FROM SAMPLING (interview gold):
generation samples from logits/temperature — an EXPLORATION distribution.
The PPO objective is about the policy's own distribution, so the ratio must
compare untempered logprobs. We therefore re-forward the finished sequences
once (no_grad) for old_logprobs, ref_logprobs and values. Training-time
recomputation then reproduces old_logprobs EXACTLY at step 0 (ratio == 1,
risk R7) because both come from the same code path on the same tensors.
Using the tempered sampling-time numbers instead makes ratio != 1 at step 0
whenever temperature != 1 — the classic haunted-PPO bug.

PER-TOKEN REWARD COMPOSITION (DESIGN.md 5.4):
  r_t = -kl_coef * (logpi(a_t) - logref(a_t))   for every response token
  r_T += score                                   scalar reward at the LAST one
The KL penalty is dense (every token pays for drifting); the task reward is
sparse (quality is judged on the whole text). GAE then spreads the sparse
signal backwards through the value function.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from src.common.generation import SamplingConfig, generate
from src.common.logprobs import per_token_logprobs, shift_mask


class PolicyWithValue(nn.Module):
    """GPT-2 LM + scalar value head sharing the backbone.

    Shared backbone (vs separate critic): halves memory — decisive on a T4 —
    and the value head reads representations the policy already computes.
    Cost: policy and value gradients interfere in the trunk; vf_coef balances.

    value head reads EVERY position: V(s_t) = value of the prefix ending at t,
    shape [B, T] — unlike the reward model's single scalar at the end.
    """

    def __init__(self, model_name: str = "gpt2", sft_checkpoint: str | None = None):
        super().__init__()
        from transformers import GPT2LMHeadModel

        self.lm = GPT2LMHeadModel.from_pretrained(model_name)
        if sft_checkpoint:
            payload = torch.load(sft_checkpoint, map_location="cpu", weights_only=False)
            self.lm.load_state_dict(payload["model"])
        # BUGFIX (review pass): GPT-2 ships with dropout p=0.1. PPO cannot
        # tolerate stochastic forwards: old_logprobs are recorded under one
        # dropout draw, training recomputes under another, and the step-0
        # ratio invariant fails SPURIOUSLY (train() puts submodules back in
        # train mode). Standard practice (TRL does the same) is to disable
        # dropout entirely for RL fine-tuning — the KL penalty, not dropout,
        # is the regularizer here.
        for m in self.lm.modules():
            if isinstance(m, nn.Dropout):
                m.p = 0.0
        hidden = self.lm.config.hidden_size
        self.value_head = nn.Linear(hidden, 1)
        nn.init.normal_(self.value_head.weight, std=1e-3)  # V starts ~0, like rewards
        nn.init.zeros_(self.value_head.bias)

    def forward(self, input_ids, attention_mask, position_ids=None, **kw):
        out = self.lm.transformer(input_ids=input_ids, attention_mask=attention_mask,
                                  position_ids=position_ids, **kw)
        h = out.last_hidden_state                       # [B, T, H]
        logits = self.lm.lm_head(h)                     # [B, T, V]
        values = self.value_head(h).squeeze(-1)         # [B, T]
        return logits, values, out

    # generation.py expects a callable returning .logits/.past_key_values —
    # give it a thin adapter so the policy generates like a plain LM.
    class _GenView:
        def __init__(self, outer): self.outer = outer
        def eval(self): self.outer.lm.eval(); return self
        def __call__(self, **kw):
            return self.outer.lm(**kw)

    def gen_view(self):
        return PolicyWithValue._GenView(self)


@dataclass
class RolloutBatch:
    """Everything PPO training consumes. All [B, T_total] unless noted.
    Alignment contract: index t in per-token tensors scores/values the token
    at sequences[:, t] — i.e. already SHIFTED to token positions (we store
    logprobs re-padded to T_total with a leading zero column, so masks align
    with sequences and nobody downstream re-derives the off-by-one)."""

    sequences: torch.Tensor        # [B, T] left-padded prompt + response
    attention_mask: torch.Tensor   # [B, T]
    response_mask: torch.Tensor    # [B, T] 1 on generated tokens (incl. EOS)
    old_logprobs: torch.Tensor     # [B, T] untempered, 0 outside response
    ref_logprobs: torch.Tensor     # [B, T] frozen reference, same alignment
    old_values: torch.Tensor       # [B, T]
    rewards: torch.Tensor          # [B, T] dense KL penalty + sparse score
    score: torch.Tensor            # [B] raw scalar task reward (for logging)


def aligned_token_logprobs(logits, sequences, mask):
    """per_token_logprobs gives [B, T-1] scoring tokens 1..T-1; re-pad to
    [B, T] with a zero at column 0 so everything shares sequences' indexing.
    Public API: the PPO trainer must use the SAME function as the rollout —
    the step-0 ratio invariant is only meaningful if both sides share code."""
    tok = per_token_logprobs(logits, sequences)                    # [B, T-1]
    tok = tok * shift_mask(mask).to(tok.dtype)
    zero = torch.zeros(tok.shape[0], 1, dtype=tok.dtype, device=tok.device)
    return torch.cat([zero, tok], dim=1)                           # [B, T]


def aligned_values(values_full: torch.Tensor, response_mask: torch.Tensor) -> torch.Tensor:
    """BUGFIX (review pass): align value predictions with ACTIONS.

    The value head at position t sees the prefix INCLUDING token t. But the
    baseline for the action at position t must be V(state BEFORE the action),
    i.e. the head's output at t-1. Using the unshifted values lets the critic
    condition on the very token it is evaluating — an information leak that
    biases every advantage (the baseline is no longer action-independent).
    Fix: shift right by one. Both rollout ('old') and training ('new') values
    go through this one function, so old/new stay consistent by construction.
    """
    B = values_full.shape[0]
    zero = torch.zeros(B, 1, dtype=values_full.dtype, device=values_full.device)
    return torch.cat([zero, values_full[:, :-1]], dim=1) * response_mask


@torch.no_grad()
def collect_rollout(policy: PolicyWithValue, ref_model, reward_fn, tokenizer,
                    prompts: list[list[int]], sampling: SamplingConfig,
                    kl_coef: float, device: str) -> RolloutBatch:
    gen = generate(policy.gen_view(), prompts, tokenizer.eos_token_id, sampling, device)
    seq, amask, rmask = gen.sequences, gen.attention_mask, gen.response_mask

    # --- one re-forward each for policy (untempered logprobs + values) & ref
    position_ids = (amask.cumsum(dim=1) - 1).clamp(min=0)
    logits, values_full, _ = policy(seq, amask, position_ids)
    old_logprobs = aligned_token_logprobs(logits, seq, rmask)      # [B, T]
    ref_logits = ref_model(input_ids=seq, attention_mask=amask,
                           position_ids=position_ids).logits
    ref_logprobs = aligned_token_logprobs(ref_logits, seq, rmask)
    values = aligned_values(values_full, rmask)   # V(state BEFORE each action)

    # --- scalar task reward on decoded text --------------------------------
    # Decode+re-encode is fine for SCORING (no logprobs involved); it buys us
    # one reward interface for both the sentiment testbed and the TL;DR RM.
    # BUGFIX (review pass): the old code decoded `seq * amask`, which turns
    # every padded position into token id 0 — which in GPT-2's vocab is "!".
    # Rewards were being computed on texts prefixed with "!!!!!..." — silently
    # off-distribution for the reward model. masked_fill with EOS instead:
    # EOS is a genuine special token, so skip_special_tokens drops it cleanly.
    eos = tokenizer.eos_token_id
    texts = tokenizer.batch_decode(seq.masked_fill(amask == 0, eos),
                                   skip_special_tokens=True)
    score = reward_fn.score(texts).to(device)                       # [B]

    # --- per-token reward composition ---------------------------------------
    rewards = -kl_coef * (old_logprobs - ref_logprobs) * rmask      # dense KL
    last_idx = rmask.cumsum(dim=1).argmax(dim=1)                    # last response pos
    rewards[torch.arange(seq.size(0), device=device), last_idx] += score

    return RolloutBatch(seq, amask, rmask, old_logprobs, ref_logprobs,
                        values, rewards, score)
