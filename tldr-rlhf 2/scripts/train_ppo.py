"""Usage:
  # Phase A — correctness gate (MUST pass before tldr):
  python scripts/train_ppo.py --task imdb
  # deliberately observe reward hacking:
  python scripts/train_ppo.py --task imdb --kl-coef 0.0 --run-name ppo-imdb-nokl
  # Phase B — the real experiment:
  python scripts/train_ppo.py --task tldr --sft-checkpoint runs/sft-v1/step_900.pt \
      --reward-checkpoint runs/rm-v1/step_2000.pt
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.ppo import PPOConfig
from src.ppo.train import train

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["imdb", "tldr"], default="imdb")
    p.add_argument("--run-name", default=None)
    p.add_argument("--output-dir", default="runs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sft-checkpoint", default="")
    p.add_argument("--reward-checkpoint", default="")
    p.add_argument("--kl-coef", type=float, default=0.05)
    p.add_argument("--iterations", type=int, default=300)
    a = p.parse_args()
    if a.task == "tldr":
        assert a.sft_checkpoint and a.reward_checkpoint, \
            "tldr PPO requires --sft-checkpoint and --reward-checkpoint (gate order!)"
    train(PPOConfig(task=a.task, run_name=a.run_name or f"ppo-{a.task}",
                    output_dir=a.output_dir, seed=a.seed,
                    sft_checkpoint=a.sft_checkpoint,
                    reward_checkpoint=a.reward_checkpoint,
                    kl_coef=a.kl_coef, iterations=a.iterations))
