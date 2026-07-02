"""Padding & masking conventions — asserted, never assumed (DESIGN.md R3).

THE CONVENTIONS (project law):
  * GPT-2 has no pad token -> pad with EOS everywhere. Harmless only because
    (a) attention_mask zeroes padding out of attention, and (b) loss masks /
    completion masks zero it out of every objective.
  * TRAINING batches are RIGHT-padded  (real tokens first). Natural for loss.
  * GENERATION batches are LEFT-padded (real tokens last). With right padding
    the model would have to continue from a pad position; with left padding
    every sequence's next token is at the same column T. See generation.py.
  * attention_mask says "is this a real token" — it is NOT the loss mask.
    Two different objects answering two different questions.

Three tiny functions instead of clever inference: masking bugs are silent
(training "works", numbers are just wrong), so the antidote is explicitness.
"""

from __future__ import annotations

import torch


def assert_right_padded(attention_mask: torch.Tensor) -> None:
    """A right-padded row's mask is monotonically non-increasing (1..10..0).
    Cheap (O(BT)) and priceless: turns 'silently wrong reward for 3 weeks'
    into 'AssertionError at step 0'. Called by every training-side consumer."""
    diffs = attention_mask[:, 1:] - attention_mask[:, :-1]   # [B, T-1]
    assert (diffs <= 0).all(), "batch is not right-padded; check the collate"


def assert_left_padded(attention_mask: torch.Tensor) -> None:
    diffs = attention_mask[:, 1:] - attention_mask[:, :-1]
    assert (diffs >= 0).all(), "batch is not left-padded; generation requires it"


def last_real_token_index(attention_mask: torch.Tensor) -> torch.Tensor:
    """Index of the final real token per row, shape [B]. RIGHT padding only.

    This is where the reward model reads its scalar (DESIGN.md risk R4):
    index = (number of real tokens) - 1. The naive `[:, -1]` reads PADDING
    for every sequence shorter than the batch max — producing a plausible-
    looking but broken RM (rewards computed from EOS-soup hidden states).
    The trivial-pair gate in the RM milestone exists to catch exactly this.
    """
    assert_right_padded(attention_mask)
    return attention_mask.sum(dim=1) - 1                     # [B]
