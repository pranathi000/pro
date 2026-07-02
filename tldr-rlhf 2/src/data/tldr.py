"""TL;DR SFT data: loading, filtering, the ONE canonical prompt template.

WHY THIS FILE EXISTS (DESIGN.md Section 4)
------------------------------------------
The whole pipeline lives or dies on distribution consistency: the preference
data (Stiennon et al. 2020) was collected over summaries of prompts in a
specific format. If SFT trains on a different format, the reward model scores
off-distribution text and every downstream comparison is quietly invalid.
Therefore `format_prompt` below is the ONLY place the template exists.
Every stage — SFT, RM, DPO, PPO, evaluation — imports it from here.

DATASETS
--------
SFT:        "CarperAI/openai_summarize_tldr"  (post -> human TL;DR pairs,
            already in the Stiennon prompt format; we re-derive the format
            ourselves from raw fields when available to keep control).
Preferences: see comparisons.py.

INTERVIEW NOTE: "why not just model.generate on raw posts?" — because the
preference data defines the distribution; the template is part of the task.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import Dataset

# GPT-2 context is 1024. Budget: prompt <= 512 tokens, completion <= 128.
# Rationale: preference-data summaries are short (~<= 48 tokens typically);
# 128 leaves headroom without letting PPO discover "reward likes long text"
# by generating forever. Frozen here so all stages share the same budget.
MAX_PROMPT_TOKENS = 512
MAX_COMPLETION_TOKENS = 128


def format_prompt(subreddit: str, title: str, post: str) -> str:
    """The canonical Stiennon-style template. NEVER redefine elsewhere.

    The trailing "\n\nTL;DR:" is the completion trigger: at inference the
    model continues from exactly here. No trailing space after the colon —
    GPT-2's BPE merges leading spaces into the next token, so ' summary'
    (with space) is the natural first completion token. A stray trailing
    space here creates a double-space token mismatch with training. This
    class of invisible-character bug costs real debugging days.
    """
    return f"SUBREDDIT: r/{subreddit}\n\nTITLE: {title}\n\nPOST: {post}\n\nTL;DR:"


def truncate_prompt(prompt_ids: list[int], max_prompt: int, tldr_suffix_ids: list[int]) -> list[int]:
    """Truncate the POST portion from the RIGHT of the post but keep the
    'TL;DR:' suffix intact.

    Naive right-truncation of the whole prompt would delete 'TL;DR:' — the
    model would never see its completion trigger (DESIGN.md M0.2 interview
    question: "what breaks if you truncate from the right?").
    """
    if len(prompt_ids) <= max_prompt:
        return prompt_ids
    keep = max_prompt - len(tldr_suffix_ids)
    return prompt_ids[:keep] + tldr_suffix_ids


@dataclass
class SFTExample:
    """Tokenized example. input_ids = prompt + completion + EOS.
    labels mirror input_ids but with prompt positions = -100 (the value
    F.cross_entropy ignores), so loss is computed on the completion ONLY.
    """

    input_ids: list[int]   # [T]
    labels: list[int]      # [T], -100 over prompt positions
    prompt_len: int


class TLDRSFTDataset(Dataset):
    """Materializes tokenized SFT examples.

    Tokenizes eagerly at construction (30k examples of <=640 tokens fits RAM
    easily) rather than lazily per __getitem__: simpler, deterministic, and
    the tokenizer never runs inside the dataloader where worker RNG /
    multiprocessing would complicate reproducibility.
    """

    def __init__(self, tokenizer, split: str = "train", max_examples: int = 30_000):
        from datasets import load_dataset
        from tqdm.auto import tqdm

        raw = load_dataset("CarperAI/openai_summarize_tldr", split=split)
        if max_examples is not None:
            raw = raw.select(range(min(max_examples, len(raw))))

        self.tokenizer = tokenizer
        tldr_suffix_ids = tokenizer.encode("\n\nTL;DR:")
        eos = tokenizer.eos_token_id
        self.examples: list[SFTExample] = []

        # VISIBILITY (post-mortem of the 'frozen' SFT run): this loop tokenizes
        # tens of thousands of rows on CPU and used to do it in total silence —
        # minutes of apparent hang before training even starts. Preprocessing
        # must always announce itself.
        for row in tqdm(raw, desc=f"tokenize tldr[{split}]", unit="ex"):
            # CarperAI fields: "prompt" (already formatted, ends with TL;DR:)
            # and "label" (the human summary). We strip and re-add nothing:
            # the dataset ships in the canonical format this file defines.
            prompt_ids = tokenizer.encode(row["prompt"])
            prompt_ids = truncate_prompt(prompt_ids, MAX_PROMPT_TOKENS, tldr_suffix_ids)
            # " " + summary: see format_prompt docstring on BPE leading spaces.
            completion_ids = tokenizer.encode(" " + row["label"].strip())[:MAX_COMPLETION_TOKENS - 1]
            completion_ids = completion_ids + [eos]  # model must learn to STOP

            input_ids = prompt_ids + completion_ids
            #                prompt masked out          completion supervised
            labels = [-100] * len(prompt_ids) + completion_ids
            self.examples.append(SFTExample(input_ids, labels, len(prompt_ids)))

        lens = [len(ex.input_ids) for ex in self.examples]
        print(f"[data] tldr[{split}]: {len(self.examples)} examples, "
              f"len mean {sum(lens)/max(len(lens),1):.0f} / max {max(lens, default=0)}",
              flush=True)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i) -> SFTExample:
        return self.examples[i]


def sft_collate(batch: list[SFTExample], pad_token_id: int) -> dict[str, torch.Tensor]:
    """Right-pad a batch to its longest sequence.

    Shapes out:
      input_ids       [B, T]   pad = EOS (GPT-2 has no pad token; DESIGN.md R3)
      attention_mask  [B, T]   1 = real token. Padding-as-EOS is harmless ONLY
                               because this mask excludes it from attention
                               AND labels=-100 excludes it from loss.
      labels          [B, T]   -100 on prompt AND padding.
    RIGHT padding is this project's training-time convention (asserted, not
    assumed, everywhere); generation uses LEFT padding — see generation.py.
    """
    T = max(len(ex.input_ids) for ex in batch)
    B = len(batch)
    input_ids = torch.full((B, T), pad_token_id, dtype=torch.long)
    labels = torch.full((B, T), -100, dtype=torch.long)
    attention_mask = torch.zeros((B, T), dtype=torch.long)
    for i, ex in enumerate(batch):
        n = len(ex.input_ids)
        input_ids[i, :n] = torch.tensor(ex.input_ids)
        labels[i, :n] = torch.tensor(ex.labels)
        attention_mask[i, :n] = 1
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
