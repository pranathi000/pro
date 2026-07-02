"""Logprob extraction verified against manual computation (DESIGN.md R2).
The reference implementation below is deliberately loop-based and dumb —
reference code should be too simple to be wrong."""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.logprobs import per_token_logprobs, sequence_logprob, shift_mask  # noqa: E402
from src.common.masking import assert_right_padded, last_real_token_index  # noqa: E402

torch.manual_seed(0)
B, T, V = 3, 7, 11


def manual_per_token(logits, input_ids):
    """log p(token_t | prefix) computed one scalar at a time."""
    out = torch.zeros(B, T - 1)
    for b in range(B):
        for t in range(1, T):
            logp_dist = F.log_softmax(logits[b, t - 1], dim=-1)   # prediction FOR t
            out[b, t - 1] = logp_dist[input_ids[b, t]]
    return out


def test_per_token_matches_manual():
    logits = torch.randn(B, T, V)
    ids = torch.randint(0, V, (B, T))
    assert torch.allclose(per_token_logprobs(logits, ids), manual_per_token(logits, ids), atol=1e-6)


def test_sequence_logprob_masks_and_sums():
    logits = torch.randn(B, T, V)
    ids = torch.randint(0, V, (B, T))
    # completion starts at different positions per row — the realistic case
    cmask = torch.zeros(B, T, dtype=torch.long)
    starts = [2, 4, 1]
    for b, s in enumerate(starts):
        cmask[b, s:] = 1
    got = sequence_logprob(logits, ids, cmask)
    ref = manual_per_token(logits, ids)
    want = torch.stack([(ref[b] * shift_mask(cmask)[b].float()).sum() for b in range(B)])
    assert torch.allclose(got, want, atol=1e-6)
    # shift check by construction: token at position s is the FIRST completion
    # token; its logprob lives at column s-1 of per-token output.
    b = 0
    s = starts[b]
    assert shift_mask(cmask)[b, s - 1] == 1 and shift_mask(cmask)[b, s - 2] == 0


def test_last_real_token_index():
    m = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]])
    assert_right_padded(m)
    assert last_real_token_index(m).tolist() == [2, 4, 0]
    left_padded = torch.tensor([[0, 0, 1, 1, 1]])
    try:
        assert_right_padded(left_padded)
        raise RuntimeError("assertion should have fired")
    except AssertionError:
        pass


if __name__ == "__main__":
    test_per_token_matches_manual()
    test_sequence_logprob_masks_and_sums()
    test_last_real_token_index()
    print("PASS test_logprobs")
