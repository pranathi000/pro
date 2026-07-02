"""DPO training: policy vs frozen SFT reference on preference pairs.

ENGINEERING SHAPE OF ONE STEP
-----------------------------
The preference collate gives [2B, T] (chosen rows then rejected rows).
  1. policy forward  [2B, T, V] -> sequence_logprob -> [2B] -> split B/B
  2. reference logprobs: PRECOMPUTED once per dataset (see below), looked up.
  3. dpo_loss(4 x [B]) -> backward -> step.

REFERENCE LOGPROB CACHING (DESIGN.md 5.3 "common mistakes"): the reference is
frozen, so its logprob for a fixed (prompt, completion) NEVER changes. We
compute all of them in one pass before training and free the reference model.
Trade-offs, honestly: costs one extra full pass + a [N] float tensor; saves a
second 124M forward per step (~40% step time) AND removes the reference from
GPU memory entirely; but it hard-requires that tokenization/masking match
between caching and training — we reuse the identical dataset object, making
drift structurally impossible. It also removes the R5 gradient-leak risk by
construction: you cannot backprop into a model that isn't there.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from configs.dpo import DPOConfig
from src.common.logging_utils import MetricsLogger, save_checkpoint, set_seed
from src.common.logprobs import sequence_logprob
from src.data.comparisons import PreferenceDataset, preference_collate
from src.dpo.loss import dpo_loss


def load_sft_policy(model_name: str, sft_checkpoint: str, device: str):
    """Both policy AND reference start as the SFT checkpoint — the reference
    IS 'the model before DPO', which is exactly what the KL constraint is
    anchored to (a base-GPT-2 reference would anchor to the wrong place)."""
    from transformers import GPT2LMHeadModel

    model = GPT2LMHeadModel.from_pretrained(model_name)
    payload = torch.load(sft_checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"])
    return model.to(device)


@torch.no_grad()
def cache_reference_logprobs(ref_model, loader, device) -> list[torch.Tensor]:
    """One pass over the (UNSHUFFLED) loader -> per-batch [2B] logprob tensors.
    eval() matters even though GPT-2 has no dropout surprises: never score
    text under stochastic regularization."""
    from tqdm.auto import tqdm

    ref_model.eval()
    out = []
    # VISIBILITY: one full forward pass over the dataset — the single longest
    # silent phase in the whole pipeline before this bar existed (~30-60 min
    # for 50k pairs on a T4). It must look like work, because it is.
    for batch in tqdm(loader, desc="caching reference logprobs", unit="batch"):
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = ref_model(input_ids=batch["input_ids"],
                           attention_mask=batch["attention_mask"]).logits
        out.append(sequence_logprob(logits, batch["input_ids"],
                                    batch["completion_mask"]).cpu())
    return out


def train(cfg: DPOConfig):
    from transformers import GPT2TokenizerFast

    set_seed(cfg.seed)
    device = cfg.device if torch.cuda.is_available() else "cpu"
    run_dir = Path(cfg.output_dir) / cfg.run_name
    tokenizer = GPT2TokenizerFast.from_pretrained(cfg.model_name)

    train_ds = PreferenceDataset(tokenizer, "train", cfg.max_examples)
    collate = lambda b: preference_collate(b, tokenizer.eos_token_id)
    # shuffle=False: reference cache is index-aligned to batch order. We
    # trade batch-order randomness for cache correctness; acceptable because
    # the dataset rows are already in no meaningful order. (A shuffled variant
    # would key the cache by example id — complexity we don't need.)
    loader = DataLoader(train_ds, cfg.batch_size, shuffle=False, collate_fn=collate)

    # ---- reference pass (then the model is GONE from GPU) -------------------
    ref = load_sft_policy(cfg.model_name, cfg.sft_checkpoint, device)
    ref_cache = cache_reference_logprobs(ref, loader, device)
    del ref
    if device == "cuda":
        torch.cuda.empty_cache()

    policy = load_sft_policy(cfg.model_name, cfg.sft_checkpoint, device)
    policy.train()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.lr)
    logger = MetricsLogger(run_dir / "metrics.jsonl", cfg.to_dict())

    from tqdm.auto import tqdm

    print(f"[dpo] {len(train_ds)} pairs | beta={cfg.beta} | ref logprobs cached, "
          f"reference model freed", flush=True)
    pbar = tqdm(total=cfg.epochs * len(loader), desc="dpo updates", unit="step")

    update = 0
    for epoch in range(cfg.epochs):
        for i, batch in enumerate(loader):
            pbar.update(1)
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = policy(input_ids=batch["input_ids"],
                            attention_mask=batch["attention_mask"]).logits   # [2B, T, V]
            logps = sequence_logprob(logits, batch["input_ids"],
                                     batch["completion_mask"])               # [2B]
            B = logps.shape[0] // 2
            ref_lp = ref_cache[i].to(device)                                 # [2B]
            loss, metrics = dpo_loss(
                logps[:B], logps[B:], ref_lp[:B], ref_lp[B:], cfg.beta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
            optimizer.step(); optimizer.zero_grad()
            update += 1
            if update % cfg.log_every == 0:
                logger.log(update, loss=loss.item(), **metrics)
                pbar.set_postfix(loss=f"{loss.item():.4f}",
                                 margin=f"{metrics['implicit_margin']:+.3f}",
                                 acc=f"{metrics['implicit_accuracy']:.3f}")
            if update % cfg.checkpoint_every == 0:
                path = save_checkpoint(run_dir, update, policy, optimizer,
                                       config_dict=cfg.to_dict(), keep_last=cfg.keep_last_checkpoints)
                pbar.write(f"[dpo] checkpoint saved: {path}")

    pbar.close()
    save_checkpoint(run_dir, update, policy, optimizer, config_dict=cfg.to_dict(),
                    keep_last=cfg.keep_last_checkpoints)
    print(f"[dpo] done: {update} updates, beta={cfg.beta}", flush=True)
