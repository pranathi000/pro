"""SFT hyperparameters. Values follow GPT-2-small fine-tuning convention;
each is a starting point with its reasoning attached, not a magic number."""

from dataclasses import dataclass

from .base import BaseConfig


@dataclass(frozen=True)
class SFTConfig(BaseConfig):
    model_name: str = "gpt2"          # 124M — DESIGN.md D1
    max_examples: int = 30_000
    epochs: int = 1                   # small model + 30k examples: ~1 epoch
                                      # before val loss turns (watch it, don't trust this)
    batch_size: int = 4               # T4 headroom: batch 8 @ seq 640 fp32 was
                                      # observed at 13-14GB (logits [B,T,50257]
                                      # dominate) — one long batch from OOM.
                                      # 4 halves peak; accum keeps effective 32.
    grad_accum_steps: int = 8         # effective batch 32 (unchanged)
    lr: float = 1e-5                  # low: we are POLISHING pretrained weights,
                                      # not learning from scratch; 1e-4 visibly
                                      # damages fluency at this scale
    warmup_steps: int = 100           # Adam's m/v estimates are garbage for the
                                      # first steps; warmup keeps early updates small
    max_grad_norm: float = 1.0        # clip: one bad batch shouldn't nuke weights
    eval_every: int = 500             # each eval is a full pass over val —
                                      # minutes of GPU time; don't burn it every
                                      # 250 updates for a curve nobody reads
    val_examples: int = 500           # 2000 was eval overkill: the val loss is a
                                      # trend signal, and 500 examples estimate it
                                      # within noise at 1/4 the cost per eval
    overfit_one_batch: bool = False   # THE correctness gate (DESIGN.md 5.1):
                                      # loss ->~0 on one repeated batch or the
                                      # loop is broken. Run before every real run.
