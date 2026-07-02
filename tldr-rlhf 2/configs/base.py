"""Base configuration shared by every training stage.

WHY THIS FILE EXISTS
--------------------
Every experiment in this project must be reconstructible from its config alone
(DESIGN.md, Section 7/D-configs). We use plain dataclasses instead of YAML/Hydra
because:
  * they are typed — a typo like `learning_rate="3e-4"` (string) fails loudly,
  * they are greppable Python, not a parallel config language,
  * `asdict()` lets us embed the exact config inside every checkpoint and every
    metrics file, so artifacts carry their own experimental conditions.

WHAT MUST NOT GO HERE
---------------------
No logic. Configs are data. The moment a config computes something, it becomes
untrustworthy as a record of "what we asked for".
"""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class BaseConfig:
    """Fields every stage (SFT / RM / DPO / PPO) needs.

    frozen=True: a config that mutates mid-run is no longer a record of the
    experiment. Freezing turns accidental `cfg.seed = ...` into an exception.
    Stage configs will subclass this and add their own hyperparameters.
    """

    # Reproducibility. One seed drives all four RNGs (python/numpy/torch-cpu/cuda).
    seed: int = 42

    # Identifies the run; used as the subdirectory name under output_dir.
    run_name: str = "dev"

    # Where checkpoints + metrics.jsonl live. On Colab, point this at a
    # mounted Google Drive path so artifacts survive the session.
    output_dir: str = "runs"

    # "cuda" or "cpu". Resolved (with fallback) by the training loop, not here —
    # configs must stay pure data and must not import torch.
    device: str = "cuda"

    # Cadences. Logging is cheap (one JSONL line); checkpointing is not
    # (model + optimizer state ≈ 3x model size on disk), hence two knobs.
    log_every: int = 10
    checkpoint_every: int = 200

    # Keep-last-N rotation. N=2 survives corruption of the newest checkpoint
    # (e.g. Colab dies mid-save despite atomic rename — see save_checkpoint).
    keep_last_checkpoints: int = 2

    def to_dict(self) -> dict:
        """Serializable snapshot, embedded in checkpoints and metric logs."""
        return asdict(self)
