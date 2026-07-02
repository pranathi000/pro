"""Human preference pairs for Reward Modeling and DPO.

Source: openai/summarize_from_feedback ("comparisons" config) — ~93k human
A/B choices between two summaries of the same Reddit post (Stiennon 2020).

CRITICAL SPLIT RULE (DESIGN.md 5.2 failure mode "accuracy suspiciously high"):
the same post appears in MANY comparison rows. A naive row-level split leaks
posts across train/validation, and the RM partially memorizes post->good-summary
instead of learning preference. We therefore split BY POST ID.

One dataset class serves both RM and DPO because they consume identical
(prompt, chosen, rejected) triples — they differ only in loss (DESIGN.md:
shared things live in one place). RM and DPO import from here; neither
re-tokenizes preferences itself.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset

from .tldr import MAX_COMPLETION_TOKENS, MAX_PROMPT_TOKENS, format_prompt, truncate_prompt


@dataclass
class PreferenceExample:
    prompt_ids: list[int]
    chosen_ids: list[int]    # completion tokens only (leading-space + EOS applied)
    rejected_ids: list[int]


def _post_split(post_id: str, val_fraction: float = 0.05) -> str:
    """Deterministic post-level split via hashing — no RNG, no state, and the
    same post lands in the same split across runs, machines, and stages.
    (Row-level random splits are how post leakage happens; see module doc.)"""
    h = int(hashlib.md5(post_id.encode()).hexdigest(), 16) % 1000
    return "val" if h < int(val_fraction * 1000) else "train"


class PreferenceDataset(Dataset):
    def __init__(self, tokenizer, split: str = "train", max_examples: int = 50_000,
                 val_fraction: float = 0.05):
        from datasets import load_dataset
        from tqdm.auto import tqdm

        raw = load_dataset("openai/summarize_from_feedback", "comparisons", split="train")
        self.tokenizer = tokenizer
        tldr_suffix_ids = tokenizer.encode("\n\nTL;DR:")
        eos = tokenizer.eos_token_id
        self.examples: list[PreferenceExample] = []

        # VISIBILITY: this scans up to ~93k rows (filtering + tokenizing) and
        # can take several minutes on a Colab CPU — it must never look frozen.
        # Note the bar counts SCANNED rows, not kept ones; the val split keeps
        # ~5%, so 'slow progress' on kept examples is expected, not a bug.
        for row in tqdm(raw, desc=f"tokenize comparisons[{split}]", unit="row"):
            if len(self.examples) >= max_examples:
                break
            info = row["info"]
            if not info.get("post"):        # dataset also contains CNN/DM rows;
                continue                    # we keep ONLY Reddit (one task!)
            if _post_split(info["id"], val_fraction) != split:
                continue

            # Same canonical template as SFT — imported, not re-written.
            prompt = format_prompt(info.get("subreddit") or "", info.get("title") or "", info["post"])
            prompt_ids = truncate_prompt(tokenizer.encode(prompt), MAX_PROMPT_TOKENS, tldr_suffix_ids)

            choice = row["choice"]  # index (0/1) of the HUMAN-preferred summary
            texts = [s["text"] for s in row["summaries"]]
            chosen, rejected = texts[choice], texts[1 - choice]
            enc = lambda t: self.tokenizer.encode(" " + t.strip())[: MAX_COMPLETION_TOKENS - 1] + [eos]
            self.examples.append(PreferenceExample(prompt_ids, enc(chosen), enc(rejected)))

        print(f"[data] comparisons[{split}]: kept {len(self.examples)} pairs",
              flush=True)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i) -> PreferenceExample:
        return self.examples[i]


def preference_collate(batch: list[PreferenceExample], pad_token_id: int) -> dict[str, torch.Tensor]:
    """Batch layout: chosen and rejected are CONCATENATED along dim 0 —
    rows [0..B) are chosen, rows [B..2B) are rejected, index-aligned so that
    row i and row B+i share prompt i.

    Why one forward pass over [2B, T] instead of two over [B, T]: chosen and
    rejected MUST be scored under identical model state; with two calls,
    anything batch-dependent (dropout draws, cudnn algo choice) can differ.
    Concatenation makes consistency structural rather than hoped-for.
    ALIGNMENT is the bug surface (DESIGN.md 5.2 "accuracy stuck at 50%"):
    shuffle chosen and rejected independently and preferences become noise.
    Keep them index-locked; tests/test_reward_loss.py exercises this.

    Shapes out (T = longest prompt+completion in EITHER half):
      input_ids [2B, T], attention_mask [2B, T],
      completion_mask [2B, T]  1 on completion tokens (incl. EOS) — RM ignores
                               it but DPO needs it; built once, here.
    """
    eos_pad = pad_token_id

    def build(ex: PreferenceExample, completion: list[int]):
        ids = ex.prompt_ids + completion
        cmask = [0] * len(ex.prompt_ids) + [1] * len(completion)
        return ids, cmask

    rows = [build(ex, ex.chosen_ids) for ex in batch] + [build(ex, ex.rejected_ids) for ex in batch]
    T = max(len(ids) for ids, _ in rows)
    n = len(rows)
    input_ids = torch.full((n, T), eos_pad, dtype=torch.long)
    attention_mask = torch.zeros((n, T), dtype=torch.long)
    completion_mask = torch.zeros((n, T), dtype=torch.long)
    for i, (ids, cmask) in enumerate(rows):
        input_ids[i, : len(ids)] = torch.tensor(ids)
        attention_mask[i, : len(ids)] = 1
        completion_mask[i, : len(ids)] = torch.tensor(cmask)
    return {"input_ids": input_ids, "attention_mask": attention_mask,
            "completion_mask": completion_mask}
