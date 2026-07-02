"""PPO training loop: rollout -> GAE -> ppo_epochs of clipped updates.

DEBUGGING ORDER when this misbehaves (DESIGN.md 5.4 — follow it, in order):
  1. step-0 ratio check (built in below, hard assert)
  2. testbed regression: does --task imdb still climb?
  3. READ THE ROLLOUTS (samples logged every eval) — text, not curves
  4. KL / entropy / explained-variance curves
  5. only then, hyperparameters.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from configs.ppo import PPOConfig
from src.common.generation import SamplingConfig
from src.common.logging_utils import MetricsLogger, save_checkpoint, set_seed
from src.ppo.gae import compute_gae, whiten
from src.ppo.loss import entropy_from_logits, ppo_policy_loss, ppo_value_loss
from src.ppo.rollout import (PolicyWithValue, RolloutBatch, aligned_token_logprobs,
                             aligned_values, collect_rollout)


def load_frozen_reference(model_name: str, sft_checkpoint: str | None, device: str):
    from transformers import GPT2LMHeadModel

    ref = GPT2LMHeadModel.from_pretrained(model_name)
    if sft_checkpoint:
        payload = torch.load(sft_checkpoint, map_location="cpu", weights_only=False)
        ref.load_state_dict(payload["model"])
    ref.to(device).eval()
    for p in ref.parameters():          # R5: freeze flags AND eval mode AND
        p.requires_grad_(False)         # only ever called under no_grad
    return ref


def build_reward(cfg: PPOConfig, tokenizer, device: str):
    """One interface, two rewards (DESIGN.md M4.2): the testbed gate must
    pass before task='tldr' is allowed to mean anything."""
    if cfg.task == "imdb":
        from src.data.imdb_testbed import SentimentReward
        return SentimentReward(device)
    from src.reward.model import RewardModel

    class RMReward:
        def __init__(self, checkpoint):
            self.rm = RewardModel(cfg.model_name).to(device).eval()
            payload = torch.load(checkpoint, map_location=device, weights_only=False)
            self.rm.load_state_dict(payload["model"])
            for p in self.rm.parameters():
                p.requires_grad_(False)
            self.tokenizer = tokenizer
            # BUGFIX (review pass): GPT-2's tokenizer has no pad token, so
            # tokenizer(texts, padding=True) raises at the FIRST tldr scoring
            # call. Standard pad=EOS convention (harmless: attention_mask
            # excludes it, and the RM reads the last REAL token; see R3/R4).
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

        @torch.no_grad()
        def score(self, texts):
            enc = self.tokenizer(texts, padding=True, truncation=True, max_length=640,
                                 return_tensors="pt").to(device)
            return self.rm(enc["input_ids"], enc["attention_mask"])

    return RMReward(cfg.reward_checkpoint)


def load_prompts(cfg: PPOConfig, tokenizer) -> list[list[int]]:
    if cfg.task == "imdb":
        from src.data.imdb_testbed import load_imdb_prompts
        return load_imdb_prompts(tokenizer)
    from src.data.tldr import TLDRSFTDataset
    ds = TLDRSFTDataset(tokenizer, "train", cfg.n_prompts)
    return [ex.input_ids[: ex.prompt_len] for ex in ds.examples]


def ppo_update(policy, optimizer, batch: RolloutBatch, cfg: PPOConfig,
               first_update_of_run: bool) -> dict:
    """ppo_epochs passes of minibatched updates over one rollout."""
    B, T = batch.sequences.shape
    advantages, returns = compute_gae(batch.rewards, batch.old_values,
                                      batch.response_mask, cfg.gamma, cfg.lam)
    advantages = whiten(advantages, batch.response_mask)

    metrics_acc: dict[str, float] = {}
    n_micro = 0
    for epoch in range(cfg.ppo_epochs):
        perm = torch.randperm(B, device=batch.sequences.device)
        for start in range(0, B, cfg.minibatch_size):
            mb = perm[start:start + cfg.minibatch_size]
            amask = batch.attention_mask[mb]
            rmask = batch.response_mask[mb].float()
            position_ids = (amask.cumsum(dim=1) - 1).clamp(min=0)
            logits, values_full, _ = policy(batch.sequences[mb], amask, position_ids)

            # SAME functions as the rollout used — the ratio invariant and the
            # value clipping are only meaningful if old/new share code paths.
            new_logprobs = aligned_token_logprobs(logits, batch.sequences[mb], rmask)
            new_values = aligned_values(values_full, rmask)

            pol_loss, pol_m = ppo_policy_loss(new_logprobs, batch.old_logprobs[mb],
                                              advantages[mb], rmask, cfg.clip_range)
            val_loss, val_m = ppo_value_loss(new_values, batch.old_values[mb],
                                             returns[mb], rmask, cfg.clip_range)

            # THE STEP-0 INVARIANT (R7): before any update this run, new and
            # old logprobs come from identical code on identical tensors —
            # ratio must be 1. A hard assert, not a log line: continuing past
            # a broken ratio wastes GPU-days on noise.
            if first_update_of_run and epoch == 0 and start == 0:
                assert abs(pol_m["ratio_mean"] - 1.0) < 1e-3, (
                    f"step-0 ratio {pol_m['ratio_mean']:.6f} != 1: generation/"
                    "training logprob mismatch (padding? temperature? dtype?)")

            loss = pol_loss + cfg.vf_coef * val_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
            optimizer.step(); optimizer.zero_grad()

            ent = entropy_from_logits(logits.detach(), rmask)
            for k, v in {**pol_m, **val_m, "entropy": float(ent),
                         "policy_loss": pol_loss.item()}.items():
                metrics_acc[k] = metrics_acc.get(k, 0.0) + v
            n_micro += 1
    return {k: v / n_micro for k, v in metrics_acc.items()}


def train(cfg: PPOConfig):
    from transformers import GPT2TokenizerFast

    set_seed(cfg.seed)
    device = cfg.device if torch.cuda.is_available() else "cpu"
    run_dir = Path(cfg.output_dir) / cfg.run_name
    tokenizer = GPT2TokenizerFast.from_pretrained(cfg.model_name)

    policy = PolicyWithValue(cfg.model_name, cfg.sft_checkpoint or None).to(device)
    ref = load_frozen_reference(cfg.model_name, cfg.sft_checkpoint or None, device)
    reward_fn = build_reward(cfg, tokenizer, device)
    prompts = load_prompts(cfg, tokenizer)
    sampling = SamplingConfig(max_new_tokens=cfg.max_new_tokens,
                              temperature=cfg.temperature)

    optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.lr)
    logger = MetricsLogger(run_dir / "metrics.jsonl", cfg.to_dict())

    from tqdm.auto import tqdm

    print(f"[ppo] task={cfg.task} | {len(prompts)} prompts | "
          f"{cfg.rollout_batch_size} episodes/rollout x {cfg.iterations} iterations "
          f"| kl_coef={cfg.kl_coef}", flush=True)
    pbar = tqdm(total=cfg.iterations, desc="ppo iterations", unit="it")

    for it in range(cfg.iterations):
        idx = torch.randint(0, len(prompts), (cfg.rollout_batch_size,))
        batch_prompts = [prompts[i] for i in idx]
        rollout = collect_rollout(policy, ref, reward_fn, tokenizer, batch_prompts,
                                  sampling, cfg.kl_coef, device)
        policy.train()
        metrics = ppo_update(policy, optimizer, rollout, cfg, first_update_of_run=(it == 0))

        # reference-KL per token: the GLOBAL drift gauge (distinct from the
        # per-update approx_kl). Rising unbounded => raise kl_coef (R8).
        ref_kl = float(((rollout.old_logprobs - rollout.ref_logprobs)
                        * rollout.response_mask).sum() / rollout.response_mask.sum())
        resp_len = float(rollout.response_mask.sum(1).float().mean())
        logger.log(it, mean_score=float(rollout.score.mean()), ref_kl=ref_kl,
                   response_len=resp_len, **metrics)
        pbar.update(1)
        pbar.set_postfix(score=f"{rollout.score.mean():+.3f}", ref_kl=f"{ref_kl:+.3f}",
                         len=f"{resp_len:.0f}")

        if it % cfg.sample_every == 0:
            # same masked_fill decode fix as rollout.py — no "!!!" artifacts
            eos = tokenizer.eos_token_id
            texts = tokenizer.batch_decode(
                rollout.sequences.masked_fill(rollout.attention_mask == 0, eos)[:2],
                skip_special_tokens=True)
            for t in texts:      # READ THE ROLLOUTS — debugging rule 3
                pbar.write(f"[it {it}] {t[:300]!r}")
            pbar.write(f"[it {it}] score {rollout.score.mean():+.3f} | ref_kl {ref_kl:+.4f} "
                       f"| len {resp_len:.1f} | clip {metrics['clip_frac']:.3f} "
                       f"| EV {metrics['explained_variance']:+.3f}")
        if it and it % cfg.checkpoint_every == 0:
            path = save_checkpoint(run_dir, it, policy, optimizer, config_dict=cfg.to_dict(),
                                   keep_last=cfg.keep_last_checkpoints)
            pbar.write(f"[ppo] checkpoint saved: {path}")

    pbar.close()
    save_checkpoint(run_dir, cfg.iterations, policy, optimizer,
                    config_dict=cfg.to_dict(), keep_last=cfg.keep_last_checkpoints)
    print(f"[ppo] done: {cfg.iterations} iterations on task={cfg.task}", flush=True)
