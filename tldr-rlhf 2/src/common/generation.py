"""Batched sampling with logprob capture — hand-written, no model.generate().

WHY NOT model.generate(): PPO needs, for every sampled token, the logprob
UNDER THE SAMPLING DISTRIBUTION THE POLICY USED, and needs a later re-forward
of the same sequence to reproduce those numbers exactly (the step-0 ratio
invariant, DESIGN.md R7). Owning the loop makes both properties inspectable.
It also removes a whole class of bugs where generate()'s internal processors
(temperature, top-k ordering) silently differ from your training-side math.

LEFT PADDING (masking.py): prompts of unequal length are padded on the LEFT
so all sequences write their next token at the same column. Two consequences
handled here and forgotten everywhere else:
  * position_ids must be computed from the attention mask (cumsum-1), or
    padded rows get wrong absolute positions (GPT-2 uses learned absolute
    position embeddings — wrong positions = subtly degraded text, no error).
  * KV cache: past_key_values carries attention over pads; the growing
    attention_mask keeps them masked.

IMPORTANT SUBTLETY (interview favorite): the logprobs captured here are under
the TEMPERED distribution (logits/temperature). PPO's ratio must compare
old and new logprobs computed with the SAME temperature — we therefore store
sampling settings in the rollout and reuse them at training time. Mixing
tempered sampling with untempered training logprobs makes ratio != 1 at step 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class SamplingConfig:
    """One shared config object; evaluation passes the SAME instance to every
    model it compares (DESIGN.md R12 — comparisons die by settings mismatch)."""
    max_new_tokens: int = 48
    temperature: float = 0.7
    top_k: int = 0            # 0 = disabled


@dataclass
class GenerationOutput:
    sequences: torch.Tensor        # [B, T_prompt + T_new]  left-padded prompt + response
    response_mask: torch.Tensor    # [B, T_total] 1 on generated tokens up to & incl. EOS
    logprobs: torch.Tensor         # [B, T_new] tempered logprob of each sampled token
    attention_mask: torch.Tensor   # [B, T_total]


def left_pad_prompts(prompts: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """[B] ragged prompt lists -> left-padded input_ids + attention_mask [B, T]."""
    T = max(len(p) for p in prompts)
    B = len(prompts)
    ids = torch.full((B, T), pad_id, dtype=torch.long)
    mask = torch.zeros((B, T), dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, T - len(p):] = torch.tensor(p)
        mask[i, T - len(p):] = 1
    return ids, mask


@torch.no_grad()
def generate(model, prompts: list[list[int]], eos_token_id: int,
             cfg: SamplingConfig, device: str) -> GenerationOutput:
    """Sample continuations token by token with a KV cache.

    Loop invariant at each step: `mask` covers everything generated so far,
    `finished` marks rows that already emitted EOS (they keep 'generating'
    pad tokens so the batch stays rectangular, but response_mask excludes
    everything after their EOS — forgetting THAT gives phantom logprobs from
    beyond-EOS garbage flowing into PPO's objective).
    """
    model.eval()
    ids, mask = left_pad_prompts(prompts, eos_token_id)
    ids, mask = ids.to(device), mask.to(device)
    B = ids.shape[0]

    # Positions: cumsum-1 over the mask; clamp keeps pad positions valid (0).
    # Left-pad row [0,0,1,1,1] -> positions [0,0,0,1,2]: real tokens 0-indexed.
    position_ids = (mask.cumsum(dim=1) - 1).clamp(min=0)          # [B, T]

    out = model(input_ids=ids, attention_mask=mask, position_ids=position_ids, use_cache=True)
    past = out.past_key_values
    next_logits = out.logits[:, -1, :]                            # [B, V]

    new_tokens, new_logprobs = [], []
    finished = torch.zeros(B, dtype=torch.bool, device=device)
    next_pos = mask.sum(dim=1)                                    # [B] next position id

    for _ in range(cfg.max_new_tokens):
        logits = next_logits / cfg.temperature                    # tempered — see module doc
        if cfg.top_k > 0:
            kth = torch.topk(logits, cfg.top_k, dim=-1).values[:, -1:]  # [B, 1]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        logp = F.log_softmax(logits, dim=-1)                      # [B, V]
        tok = torch.multinomial(logp.exp(), num_samples=1).squeeze(-1)   # [B] sample
        tok = torch.where(finished, torch.full_like(tok, eos_token_id), tok)

        new_tokens.append(tok)
        new_logprobs.append(torch.gather(logp, 1, tok.unsqueeze(1)).squeeze(1))  # [B]
        finished = finished | (tok == eos_token_id)

        mask = torch.cat([mask, torch.ones(B, 1, dtype=mask.dtype, device=device)], dim=1)
        out = model(input_ids=tok.unsqueeze(1), attention_mask=mask,
                    position_ids=next_pos.unsqueeze(1), use_cache=True,
                    past_key_values=past)
        past = out.past_key_values
        next_logits = out.logits[:, -1, :]
        next_pos = next_pos + 1
        if bool(finished.all()):
            break

    tokens = torch.stack(new_tokens, dim=1)                       # [B, T_new]
    logprobs = torch.stack(new_logprobs, dim=1)                   # [B, T_new]
    sequences = torch.cat([ids, tokens], dim=1)                   # [B, T_total]

    # response_mask: generated tokens up to and INCLUDING first EOS, 0 after.
    is_eos = tokens == eos_token_id
    after_eos = is_eos.cumsum(dim=1) - is_eos.long() > 0          # strictly after 1st EOS
    resp = (~after_eos).long()                                    # [B, T_new]
    T_prompt = ids.shape[1]
    response_mask = torch.cat(
        [torch.zeros(B, T_prompt, dtype=torch.long, device=device), resp], dim=1)
    attention_mask = torch.cat(
        [mask[:, :T_prompt], resp], dim=1)  # post-EOS pads excluded from attention too

    return GenerationOutput(sequences, response_mask, logprobs, attention_mask)
