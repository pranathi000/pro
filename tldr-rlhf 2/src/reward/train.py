"""Reward model training + the honesty analyses (DESIGN.md M2.2).

Gates and analyses built into the run, not bolted on:
  * trivial-pair gate: reference summary vs shuffled-token gibberish must be
    ranked correctly ~100% of the time. Anything less = code bug, not data.
  * length-bias probe: corr(reward, completion length) on validation —
    measured and logged, because PPO will exploit whatever we find here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from configs.reward import RewardConfig
from src.common.logging_utils import MetricsLogger, save_checkpoint, set_seed
from src.data.comparisons import PreferenceDataset, preference_collate
from src.reward.loss import bradley_terry_loss
from src.reward.model import RewardModel


def split_rewards(rewards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[2B] -> ([B] chosen, [B] rejected). The collate guarantees layout:
    first half chosen, second half rejected, index-aligned (comparisons.py)."""
    B = rewards.shape[0] // 2
    return rewards[:B], rewards[B:]


@torch.no_grad()
def validate(model, loader, device) -> dict:
    model.eval()
    correct, total, margin_sum = 0, 0, 0.0
    lengths, rewards_flat = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        r = model(batch["input_ids"], batch["attention_mask"])
        rc, rr = split_rewards(r)
        correct += int((rc > rr).sum()); total += rc.numel()
        margin_sum += float((rc - rr).sum())
        # length-bias bookkeeping: completion lengths for every row
        lengths.append(batch["completion_mask"].sum(dim=1).float())
        rewards_flat.append(r)
    model.train()
    L = torch.cat(lengths); R = torch.cat(rewards_flat)
    # Pearson correlation reward<->length: THE number PPO will try to exploit.
    corr = float(((L - L.mean()) * (R - R.mean())).mean() / (L.std() * R.std() + 1e-8))
    return {"val_accuracy": correct / total, "val_margin": margin_sum / total,
            "reward_length_corr": corr}


@torch.no_grad()
def trivial_pair_gate(model, tokenizer, val_ds, device, n: int = 20) -> float:
    """Real human summary vs the SAME tokens randomly shuffled. If the RM
    cannot rank these, no hyperparameter is at fault — the wiring is (R4)."""
    import random as _random

    g = _random.Random(0)
    correct = 0
    for i in range(min(n, len(val_ds))):
        ex = val_ds[i]
        gib = list(ex.chosen_ids[:-1]); g.shuffle(gib); gib = gib + [ex.chosen_ids[-1]]
        from src.data.comparisons import PreferenceExample, preference_collate as pc
        batch = pc([PreferenceExample(ex.prompt_ids, ex.chosen_ids, gib)],
                   tokenizer.eos_token_id)
        batch = {k: v.to(device) for k, v in batch.items()}
        r = model(batch["input_ids"], batch["attention_mask"])
        correct += int(r[0] > r[1])
    return correct / min(n, len(val_ds))


def train(cfg: RewardConfig):
    from transformers import GPT2TokenizerFast

    set_seed(cfg.seed)
    device = cfg.device if torch.cuda.is_available() else "cpu"
    run_dir = Path(cfg.output_dir) / cfg.run_name
    tokenizer = GPT2TokenizerFast.from_pretrained(cfg.model_name)

    model = RewardModel(cfg.model_name, cfg.sft_checkpoint).to(device)
    train_ds = PreferenceDataset(tokenizer, "train", cfg.max_examples)
    val_ds = PreferenceDataset(tokenizer, "val", cfg.val_examples)
    collate = lambda b: preference_collate(b, tokenizer.eos_token_id)
    train_loader = DataLoader(train_ds, cfg.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, cfg.batch_size, shuffle=False, collate_fn=collate)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    logger = MetricsLogger(run_dir / "metrics.jsonl", cfg.to_dict())

    from tqdm.auto import tqdm

    print(f"[rm] {len(train_ds)} train pairs | {len(val_ds)} val pairs | "
          f"sft_init={'yes' if cfg.sft_checkpoint else 'NO (base-init ablation)'}",
          flush=True)
    pbar = tqdm(total=cfg.epochs * len(train_loader), desc="rm updates", unit="step")

    update = 0
    for epoch in range(cfg.epochs):          # RMs overfit FAST; default 1 epoch
        for batch in train_loader:
            pbar.update(1)
            batch = {k: v.to(device) for k, v in batch.items()}
            rewards = model(batch["input_ids"], batch["attention_mask"])   # [2B]
            loss, metrics = bradley_terry_loss(*split_rewards(rewards))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step(); optimizer.zero_grad()
            update += 1
            if update % cfg.log_every == 0:
                logger.log(update, loss=loss.item(), **metrics)
                pbar.set_postfix(loss=f"{loss.item():.4f}",
                                 acc=f"{metrics['accuracy']:.3f}")
            if update % cfg.eval_every == 0:
                pbar.write(f"[rm] update {update}: validating on {len(val_ds)} pairs...")
                v = validate(model, val_loader, device)
                logger.log(update, **v)
                pbar.write(f"[rm] update {update}: val_acc {v['val_accuracy']:.3f} "
                           f"(ceiling ~0.70) | len-corr {v['reward_length_corr']:+.3f}")
            if update % cfg.checkpoint_every == 0:
                path = save_checkpoint(run_dir, update, model, optimizer,
                                       config_dict=cfg.to_dict(), keep_last=cfg.keep_last_checkpoints)
                pbar.write(f"[rm] checkpoint saved: {path}")

    pbar.close()
    final = validate(model, val_loader, device)
    gate = trivial_pair_gate(model, tokenizer, val_ds, device)
    logger.log(update, **final, trivial_gate=gate)
    save_checkpoint(run_dir, update, model, optimizer, config_dict=cfg.to_dict(),
                    keep_last=cfg.keep_last_checkpoints)
    print(f"val acc {final['val_accuracy']:.3f} (ceiling ~0.70) | "
          f"len-corr {final['reward_length_corr']:+.3f} | trivial gate {gate:.2f} "
          f"{'PASS' if gate >= 0.95 else 'FAIL — fix the code before proceeding'}")
