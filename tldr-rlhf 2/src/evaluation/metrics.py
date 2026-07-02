"""Evaluation metrics. Multiple weak judges, honestly combined (DESIGN.md D6):
no single number below is trustworthy alone; the DASHBOARD is the metric."""

from __future__ import annotations

import torch


def distinct_n(token_lists: list[list[int]], n: int = 2) -> float:
    """Unique n-grams / total n-grams across completions. Entropy/mode
    collapse (PPO's repetitive-degeneration failure) shows up here first:
    healthy sampling ~0.6-0.9 distinct-2; collapse drives it toward 0."""
    total, unique = 0, set()
    for toks in token_lists:
        grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
        total += len(grams)
        unique.update(grams)
    return len(unique) / max(total, 1)


def length_stats(token_lists: list[list[int]]) -> dict:
    """Report lengths ALONGSIDE win rates, always (risk R12/DESIGN.md 5.5):
    if a model 'wins' while writing 2x longer summaries, you are likely
    watching the RM's length bias, not quality."""
    lens = torch.tensor([float(len(t)) for t in token_lists])
    return {"len_mean": lens.mean().item(), "len_std": lens.std().item(),
            "len_median": lens.median().item()}


@torch.no_grad()
def mean_kl_from_sft(policy, sft_model, sequences, attention_mask,
                     response_mask, device) -> float:
    """Per-token KL(policy||SFT) averaged over generated tokens — 'how far
    did alignment move the model'. Methods must be compared at similar KL:
    reporting 'DPO beats PPO' when DPO sits at 3x the KL distance is
    comparing different points on the same tradeoff curve, not two methods.

    Estimator note: full KL over the vocab (exact per position), not the
    sampled-token approximation — one extra forward, zero estimator variance.
    """
    from src.common.logprobs import shift_mask
    import torch.nn.functional as F

    # MEMORY (review pass): the full-vocab log-softmax is [B, T-1, 50257] fp32
    # ~= 1.8GB at B=16 — and TWO of them, plus intermediates, while several
    # models sit resident on the T4. Chunk over rows: exactness kept, peak
    # memory divided by B/chunk. This is a bandwidth-vs-peak trade, and during
    # evaluation peak is what OOMs you.
    chunk = 4
    total_kl, total_m = 0.0, 0.0
    for s in range(0, sequences.shape[0], chunk):
        seq = sequences[s:s + chunk]
        am = attention_mask[s:s + chunk]
        pos = (am.cumsum(dim=1) - 1).clamp(min=0)
        lp_new = F.log_softmax(policy(input_ids=seq, attention_mask=am,
                                      position_ids=pos).logits[:, :-1], dim=-1)
        lp_sft = F.log_softmax(sft_model(input_ids=seq, attention_mask=am,
                                         position_ids=pos).logits[:, :-1], dim=-1)
        kl = (lp_new.exp() * (lp_new - lp_sft)).sum(-1)      # [b, T-1] exact KL
        m = shift_mask(response_mask[s:s + chunk]).float()
        total_kl += float((kl * m).sum()); total_m += float(m.sum())
    return total_kl / max(total_m, 1.0)


def pairwise_win_rate(scores_a: torch.Tensor, scores_b: torch.Tensor) -> dict:
    """P(model A's completion outscores model B's on the same prompt), with
    ties split. THE CIRCULARITY CAVEAT (DESIGN.md 5.5), permanently attached:
    when the judge is the reward model and A == PPO, A trained ON this judge;
    its win rate is inflated by construction. compare.py prints this warning
    next to every RM-judged table — the repo's headline honest finding."""
    wins = (scores_a > scores_b).float()
    ties = (scores_a == scores_b).float()
    return {"win_rate": float((wins + 0.5 * ties).mean()),
            "n": int(scores_a.numel())}
