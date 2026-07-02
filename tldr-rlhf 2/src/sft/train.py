"""SFT: teach GPT-2 the TL;DR format by imitating human summaries.

WHAT THE LOSS IS
----------------
Token-level cross-entropy on COMPLETION tokens only. The labels tensor from
sft_collate carries -100 on prompt and padding; F.cross_entropy ignores those
positions. Loss shift (R2): logits[:, t] predict labels[:, t+1], so we drop
the last logit column and the first label column before flattening.

WHY WE NORMALIZE BY SUPERVISED-TOKEN COUNT (subtle, DESIGN.md 5.1):
cross_entropy(reduction="mean") would average over ALL unmasked positions in
the flattened batch, so a batch with one long summary and seven short ones
weights the long one's tokens equally — fine. But per-microbatch means under
gradient accumulation weight microbatches equally regardless of token count.
We therefore sum and divide by the accumulated token count: gradient identical
to full-batch training. This is the kind of detail interviews probe.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from configs.sft import SFTConfig
from src.common.logging_utils import (MetricsLogger, latest_checkpoint,
                                      load_checkpoint, save_checkpoint, set_seed)
from src.common.masking import assert_right_padded
from src.data.tldr import TLDRSFTDataset, sft_collate


def masked_lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Returns (SUM of token losses, number of supervised tokens).

    logits [B, T, V]; labels [B, T] with -100 on ignored positions.
    Shift then flatten: cross_entropy wants [N, V] vs [N].
    """
    shift_logits = logits[:, :-1, :].contiguous()        # [B, T-1, V]
    shift_labels = labels[:, 1:].contiguous()            # [B, T-1]
    loss_sum = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),    # [B*(T-1), V]
        shift_labels.view(-1),                           # [B*(T-1)]
        ignore_index=-100, reduction="sum",
    )
    n_tokens = int((shift_labels != -100).sum())
    return loss_sum, n_tokens


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    """Held-out mean loss per supervised token (exp() of this = perplexity)."""
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(input_ids=batch["input_ids"],
                       attention_mask=batch["attention_mask"]).logits
        s, n = masked_lm_loss(logits, batch["labels"])
        total, count = total + float(s), count + n
    model.train()
    return total / max(count, 1)


def train(cfg: SFTConfig, resume: bool = False):
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    set_seed(cfg.seed)
    device = cfg.device if torch.cuda.is_available() else "cpu"
    run_dir = Path(cfg.output_dir) / cfg.run_name

    tokenizer = GPT2TokenizerFast.from_pretrained(cfg.model_name)
    model = GPT2LMHeadModel.from_pretrained(cfg.model_name).to(device)

    print(f"[sft] device={device} | model={cfg.model_name} | run={cfg.run_name}", flush=True)
    print("[sft] building datasets (tokenization runs on CPU — progress bars below)", flush=True)
    train_ds = TLDRSFTDataset(tokenizer, "train", cfg.max_examples)
    val_ds = TLDRSFTDataset(tokenizer, "valid", cfg.val_examples)
    collate = lambda b: sft_collate(b, tokenizer.eos_token_id)
    # shuffle draws from torch's (seeded, checkpointed) global RNG — M0.1.
    train_loader = DataLoader(train_ds, cfg.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, cfg.batch_size, shuffle=False, collate_fn=collate)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    total_updates = cfg.epochs * len(train_loader) // cfg.grad_accum_steps
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        # linear warmup then linear decay — the standard fine-tuning schedule
        lambda u: min(1.0, u / max(1, cfg.warmup_steps)) *
                  max(0.0, 1 - max(0, u - cfg.warmup_steps) / max(1, total_updates - cfg.warmup_steps)),
    )

    start_step = 0
    if resume and latest_checkpoint(run_dir):
        start_step = load_checkpoint(latest_checkpoint(run_dir), model, optimizer,
                                     scheduler, device)
    logger = MetricsLogger(run_dir / "metrics.jsonl", cfg.to_dict())

    if cfg.overfit_one_batch:
        # THE GATE: memorize one batch. Reaching ~0 proves data->loss->grad->
        # update is wired correctly. NOT reaching it localizes the bug to the
        # loop, not the data/model. (It proves nothing about generalization.)
        batch = next(iter(train_loader))
        batch = {k: v.to(device) for k, v in batch.items()}
        for step in range(300):
            s, n = masked_lm_loss(model(input_ids=batch["input_ids"],
                                        attention_mask=batch["attention_mask"]).logits,
                                  batch["labels"])
            loss = s / n
            loss.backward()
            optimizer.step(); optimizer.zero_grad()
            if step % 20 == 0:
                print(f"overfit step {step}: loss {loss.item():.4f}")
        return

    # ROOT-CAUSE FIX (the '20 minutes of silence' incident): this loop used to
    # write metrics ONLY to metrics.jsonl — a healthy run was indistinguishable
    # from a hung one at the terminal. Rule now enforced in every trainer:
    # every loop that can run for minutes owns a tqdm bar, and every metric
    # written to the log is also echoed to stdout.
    from tqdm.auto import tqdm

    total_micro = cfg.epochs * len(train_loader)
    pbar = tqdm(total=total_micro, desc="sft microbatches", unit="mb",
                initial=start_step * cfg.grad_accum_steps)
    print(f"[sft] {len(train_ds)} train ex | {len(train_loader)} microbatches/epoch "
          f"| effective batch {cfg.batch_size * cfg.grad_accum_steps} "
          f"| ~{total_updates} optimizer updates", flush=True)

    model.train()
    update, accum_loss, accum_tokens = start_step, 0.0, 0
    for epoch in range(cfg.epochs):
        for i, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            assert_right_padded(batch["attention_mask"])
            logits = model(input_ids=batch["input_ids"],
                           attention_mask=batch["attention_mask"]).logits
            loss_sum, n_tok = masked_lm_loss(logits, batch["labels"])
            # backward on the SUM; normalize at update time by total tokens so
            # accumulation is mathematically identical to a big batch.
            loss_sum.backward()
            accum_loss += float(loss_sum); accum_tokens += n_tok
            pbar.update(1)

            if (i + 1) % cfg.grad_accum_steps == 0:
                # grads currently hold d(sum)/dw; rescale to d(mean)/dw.
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad /= accum_tokens
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step(); scheduler.step(); optimizer.zero_grad()
                update += 1

                if update % cfg.log_every == 0:
                    tl = accum_loss / accum_tokens
                    logger.log(update, train_loss=tl, lr=scheduler.get_last_lr()[0])
                    pbar.set_postfix(update=update, train_loss=f"{tl:.4f}")
                accum_loss, accum_tokens = 0.0, 0
                if update % cfg.eval_every == 0:
                    pbar.write(f"[sft] update {update}: running validation "
                               f"({len(val_ds)} examples)...")
                    val = evaluate(model, val_loader, device)
                    logger.log(update, val_loss=val, val_ppl=float(torch.tensor(val).exp()))
                    pbar.write(f"[sft] update {update}: val_loss {val:.4f} "
                               f"(ppl {torch.tensor(val).exp():.1f})")
                if update % cfg.checkpoint_every == 0:
                    path = save_checkpoint(run_dir, update, model, optimizer, scheduler,
                                           cfg.to_dict(), cfg.keep_last_checkpoints)
                    pbar.write(f"[sft] checkpoint saved: {path}")

    pbar.close()
    save_checkpoint(run_dir, update, model, optimizer, scheduler, cfg.to_dict(),
                    cfg.keep_last_checkpoints)
    print(f"[sft] done at update {update}; "
          f"final val loss {evaluate(model, val_loader, device):.4f}", flush=True)
