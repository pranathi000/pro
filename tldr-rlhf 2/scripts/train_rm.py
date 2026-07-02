"""Usage: python scripts/train_rm.py --sft-checkpoint runs/sft-v1/step_900.pt"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.reward import RewardConfig
from src.reward.train import train

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", default="rm-dev")
    p.add_argument("--output-dir", default="runs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sft-checkpoint", default=None,
                   help="omit to run the base-init ablation")
    a = p.parse_args()
    train(RewardConfig(run_name=a.run_name, output_dir=a.output_dir, seed=a.seed,
                       sft_checkpoint=a.sft_checkpoint))
