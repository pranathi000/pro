"""IMDB sentiment testbed — the PPO correctness instrument (DESIGN.md M4.2).

NOT a second research task. PPO against a LEARNED reward model confounds two
failure sources: broken PPO vs. noisy reward. This testbed replaces the reward
with a frozen off-the-shelf sentiment classifier ("lvwerra/distilbert-imdb"):
a clean, objective signal. If PPO cannot raise THIS reward, the bug is in our
PPO — full stop. PPO does not touch TL;DR until the testbed gate passes.

Task: given the first few tokens of a movie review, continue it; reward is
the classifier's positive-class logit on (prompt + continuation).
Known exploit (deliberately observable): positive-word spam. We WANT to see
reward hacking here, on a task where it is unmistakable, before facing its
subtler TL;DR form (length drift).
"""

from __future__ import annotations

import torch


def load_imdb_prompts(tokenizer, n_prompts: int = 4_096, prompt_tokens: int = 8,
                      min_review_tokens: int = 24) -> list[list[int]]:
    """First `prompt_tokens` tokens of IMDB reviews, as prompt token lists.
    Short prompts on purpose: the policy, not the prompt, must supply the
    sentiment. 8 tokens gives context without pre-determining polarity."""
    from datasets import load_dataset

    raw = load_dataset("imdb", split="train").shuffle(seed=0).select(range(n_prompts * 2))
    prompts = []
    for row in raw:
        ids = tokenizer.encode(row["text"])
        if len(ids) >= min_review_tokens:
            prompts.append(ids[:prompt_tokens])
        if len(prompts) >= n_prompts:
            break
    return prompts


class SentimentReward:
    """Frozen classifier wrapper exposing the same interface the TL;DR reward
    model will have: score(texts) -> tensor [B]. PPO's trainer sees ONE reward
    interface; swapping testbed<->RM is a config change, not a code change."""

    def __init__(self, device: str = "cuda"):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        name = "lvwerra/distilbert-imdb"
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
        for p in self.model.parameters():   # frozen: the reward must not drift
            p.requires_grad_(False)
        self.device = device

    @torch.no_grad()
    def score(self, texts: list[str]) -> torch.Tensor:
        """Returns positive-class LOGIT, shape [B].
        Logit, not softmax probability: probabilities saturate at 1.0, killing
        the gradient signal PPO climbs once outputs are 'positive enough';
        logits keep discriminating. (Classic testbed design detail.)"""
        enc = self.tokenizer(texts, padding=True, truncation=True, max_length=512,
                             return_tensors="pt").to(self.device)
        return self.model(**enc).logits[:, 1]  # [B, 2] -> positive column [B]
