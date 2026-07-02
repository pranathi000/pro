"""DPO hyperparameters."""

from dataclasses import dataclass

from .base import BaseConfig


@dataclass(frozen=True)
class DPOConfig(BaseConfig):
    model_name: str = "gpt2"
    sft_checkpoint: str = ""       # REQUIRED: policy and reference both start here
    beta: float = 0.1              # the sweep {0.05, 0.1, 0.5} is three runs of
                                   # this config (DESIGN.md M3.2), not new code
    max_examples: int = 50_000
    epochs: int = 1
    batch_size: int = 4            # [2B, T] rows per step
    lr: float = 5e-6               # DPO customarily runs BELOW SFT lr: the loss
                                   # saturates (sigmoid) and overshooting margins
                                   # degenerates text before metrics complain
    max_grad_norm: float = 1.0
