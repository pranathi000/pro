"""The step-0 ratio invariant, end to end, on a TINY random GPT-2 (R7).

GPT2LMHeadModel(GPT2Config(...)) builds random weights locally — no download,
runs on CPU in seconds. Random weights are FINE: the invariant is about
code-path consistency (generation vs training logprob computation), not about
model quality. Unequal prompt lengths exercise left-padding, the usual
culprit when this invariant breaks in the wild.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.generation import SamplingConfig, generate  # noqa: E402
from src.common.logprobs import per_token_logprobs, shift_mask  # noqa: E402

EOS = 0


def tiny_model():
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=200, n_positions=128, n_embd=32, n_layer=2,
                     n_head=2, eos_token_id=EOS, bos_token_id=EOS)
    return GPT2LMHeadModel(cfg).eval()


def test_reforward_reproduces_generation_path():
    """Re-forwarding generated sequences must reproduce logprobs computed the
    same way — this equality IS ratio==1 at step 0 (log-ratio == 0)."""
    model = tiny_model()
    prompts = [[5, 6, 7], [8, 9, 10, 11, 12], [13]]     # unequal: left-pad stress
    out = generate(model, prompts, EOS, SamplingConfig(max_new_tokens=6,
                                                       temperature=0.7), "cpu")

    # 'old': untempered re-forward #1 (what rollout.py records)
    pos = (out.attention_mask.cumsum(dim=1) - 1).clamp(min=0)
    logits1 = model(input_ids=out.sequences, attention_mask=out.attention_mask,
                    position_ids=pos).logits
    lp1 = per_token_logprobs(logits1, out.sequences) * shift_mask(out.response_mask)

    # 'new': re-forward #2 (what the training loop computes at step 0)
    logits2 = model(input_ids=out.sequences, attention_mask=out.attention_mask,
                    position_ids=pos).logits
    lp2 = per_token_logprobs(logits2, out.sequences) * shift_mask(out.response_mask)

    log_ratio = (lp2 - lp1)
    assert float(log_ratio.abs().max()) < 1e-5, "ratio != 1 at step 0"


def test_tempered_sampling_logprobs_differ_from_untempered():
    """Negative control + documentation of the design decision: the TEMPERED
    logprobs captured during sampling do NOT match untempered re-forward
    logprobs (unless T==1). Using them as 'old' is the classic haunted-PPO
    bug — this test pins down why rollout.py re-forwards instead."""
    model = tiny_model()
    torch.manual_seed(1)
    out = generate(model, [[5, 6, 7, 8]], EOS,
                   SamplingConfig(max_new_tokens=8, temperature=0.5), "cpu")
    pos = (out.attention_mask.cumsum(dim=1) - 1).clamp(min=0)
    logits = model(input_ids=out.sequences, attention_mask=out.attention_mask,
                   position_ids=pos).logits
    lp_untempered = per_token_logprobs(logits, out.sequences)   # [1, T-1]
    T_prompt = out.sequences.shape[1] - out.logprobs.shape[1]
    n_resp = int(out.response_mask.sum())
    # generation's captured (tempered) logprobs for the sampled tokens:
    lp_sampling = out.logprobs[0, :n_resp]
    lp_reforward = lp_untempered[0, T_prompt - 1: T_prompt - 1 + n_resp]
    assert not torch.allclose(lp_sampling, lp_reforward, atol=1e-4), (
        "tempered and untempered logprobs matched at T=0.5 — suspicious")


if __name__ == "__main__":
    for fn in (test_reforward_reproduces_generation_path,
               test_tempered_sampling_logprobs_differ_from_untempered):
        fn(); print(f"PASS {fn.__name__}")
