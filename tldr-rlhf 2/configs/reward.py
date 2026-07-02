"""Reward model hyperparameters."""

from dataclasses import dataclass

from .base import BaseConfig


@dataclass(frozen=True)
class RewardConfig(BaseConfig):
    model_name: str = "gpt2"
    sft_checkpoint: str | None = None   # path to SFT step_*.pt; None = base-init
                                        # (the DESIGN.md M2.1 ablation is this flag)
    max_examples: int = 50_000
    epochs: int = 1                     # RMs overfit within ~1 epoch (DESIGN.md 5.2)
    batch_size: int = 4                 # rows are [2B, T<=640]; effective pairs/step = 4
    lr: float = 1e-5
    max_grad_norm: float = 1.0
    eval_every: int = 500
    val_examples: int = 1_000           # 4000 made each mid-training validation
                                        # a ~1000-batch pass (minutes of GPU);
                                        # 1000 pairs estimate accuracy to ~±1.5%,
                                        # plenty for a trend line
