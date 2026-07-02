"""Thin entry point (DESIGN.md: scripts contain no logic).
Usage:
  python scripts/train_sft.py --run-name sft-v1
  python scripts/train_sft.py --overfit-one-batch     # correctness gate
  python scripts/train_sft.py --run-name sft-v1 --resume
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.sft import SFTConfig
from src.sft.train import train

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", default="sft-dev")
    p.add_argument("--output-dir", default="runs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--overfit-one-batch", action="store_true")
    a = p.parse_args()
    cfg = SFTConfig(run_name=a.run_name, output_dir=a.output_dir, seed=a.seed,
                    overfit_one_batch=a.overfit_one_batch)
    train(cfg, resume=a.resume)
