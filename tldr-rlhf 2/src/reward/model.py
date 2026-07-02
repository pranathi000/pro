"""Reward model: GPT-2 backbone + scalar head at the last real token.

DESIGN (DESIGN.md M2.1):
  * Backbone initialized from the SFT CHECKPOINT, not base GPT-2: the RM must
    judge text drawn from (near) the SFT distribution; sharing that
    representation measurably improves preference accuracy (ablatable:
    pass sft_checkpoint=None).
  * Scalar head reads the hidden state at the LAST NON-PADDING token — the
    only position whose hidden state has attended to the entire sequence.
    `hidden[:, -1]` instead reads PADDING for any sequence shorter than the
    batch max: the classic silently-broken RM (risk R4). The indexing goes
    through masking.last_real_token_index, which asserts right padding.
  * Head initialized to small weights so initial rewards ~ 0: BT loss at
    init then sits near log 2 = 0.693 — a checkable invariant (see tests).
"""

from __future__ import annotations

import torch
from torch import nn

from src.common.masking import last_real_token_index


class RewardModel(nn.Module):
    def __init__(self, model_name: str = "gpt2", sft_checkpoint: str | None = None):
        super().__init__()
        from transformers import GPT2Model

        # GPT2Model, not GPT2LMHeadModel: we need hidden states, not logits.
        # (The LM head is 38M tied params we'd carry for nothing.)
        self.backbone = GPT2Model.from_pretrained(model_name)
        if sft_checkpoint is not None:
            payload = torch.load(sft_checkpoint, map_location="cpu", weights_only=False)
            # SFT saved a GPT2LMHeadModel state_dict; its backbone keys are
            # prefixed "transformer.". Strip and load; LM-head keys are
            # dropped by strict=False on the FILTERED dict (we filter
            # explicitly rather than lean on strict=False for everything —
            # silent key mismatches are how wrong weights load "successfully").
            sd = {k[len("transformer."):]: v for k, v in payload["model"].items()
                  if k.startswith("transformer.")}
            missing, unexpected = self.backbone.load_state_dict(sd, strict=False)
            assert not unexpected, f"unexpected keys loading SFT backbone: {unexpected[:5]}"

        hidden = self.backbone.config.hidden_size          # 768 for gpt2
        self.reward_head = nn.Linear(hidden, 1)
        # Small init => rewards start near 0 => BT loss starts near log 2.
        nn.init.normal_(self.reward_head.weight, std=1e-3)
        nn.init.zeros_(self.reward_head.bias)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """input_ids/attention_mask [B, T] (right-padded) -> rewards [B]."""
        hidden = self.backbone(input_ids=input_ids,
                               attention_mask=attention_mask).last_hidden_state  # [B, T, H]
        idx = last_real_token_index(attention_mask)                              # [B]
        # Batched row-wise selection: hidden[b, idx[b], :] for each b.
        last = hidden[torch.arange(hidden.size(0), device=hidden.device), idx]   # [B, H]
        return self.reward_head(last).squeeze(-1)                                # [B]
