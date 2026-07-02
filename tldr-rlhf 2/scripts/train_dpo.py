"""Usage: python scripts/train_dpo.py --sft-checkpoint runs/sft-v1/step_900.pt --beta 0.1"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.dpo import DPOConfig
from src.dpo.train import train

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", default=None)
    p.add_argument("--output-dir", default="runs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sft-checkpoint", required=True)
    p.add_argument("--beta", type=float, default=0.1)
    a = p.parse_args()
    run_name = a.run_name or f"dpo-beta{a.beta}"
    train(DPOConfig(run_name=run_name, output_dir=a.output_dir, seed=a.seed,
                    sft_checkpoint=a.sft_checkpoint, beta=a.beta))
