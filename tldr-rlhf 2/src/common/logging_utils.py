"""Seeding, metric logging, and checkpointing — the reproducibility spine.

WHY THIS FILE EXISTS
--------------------
DESIGN.md M0.1: every later stage (SFT/RM/DPO/PPO) imports its reproducibility
machinery from here. A resume bug fixed here is fixed everywhere. This module
is deliberately boring; boring is what you want from the code you must trust
while debugging the exciting failures later (KL explosions, reward hacking).

The three jobs:
  1. set_seed / RNG state capture  -> runs are repeatable and resumable
  2. MetricsLogger (append-only JSONL) -> metrics survive crashes; no service deps
  3. save_checkpoint / load_checkpoint -> kill-and-resume with NO training spike
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Seeding & RNG state
# ---------------------------------------------------------------------------


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed all four RNG families a training run can consume.

    Why four? `torch.manual_seed` covers torch-CPU and torch-CUDA, but Python's
    `random` and NumPy have independent generators — and HF `datasets`
    shuffling can draw from either. Seeding only torch is the classic
    "my run isn't reproducible and I don't know why" bug.

    deterministic=True additionally forces deterministic CUDA kernels.
    Policy (DESIGN.md M0.1): keep it OFF for normal runs (it costs speed and
    forbids some ops); switch it ON only when hunting a nondeterminism bug.
    Seeding alone gives ~1e-6 run-to-run noise on GPU (atomic-add ordering),
    which is acceptable for every experiment in this project.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # seeds CPU generator AND all CUDA generators
    if deterministic:
        # cudnn.benchmark picks conv algorithms by timing — timing varies run
        # to run, so it must be off for determinism.
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)


def get_rng_state() -> dict[str, Any]:
    """Snapshot every RNG stream. Stored inside checkpoints.

    Why checkpoints need this: after resume, the *next* random draws
    (dataloader shuffle order, dropout masks, sampling during generation)
    must be the ones the unbroken run would have made. Restoring parameters
    but not RNG state gives a run that looks fine but silently follows a
    different data order — untestable, unattributable divergence. This is
    the checkpoint component almost everyone forgets.
    """
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        # One state per visible GPU. Empty list on CPU-only machines.
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    return state


def set_rng_state(state: dict[str, Any]) -> None:
    """Inverse of get_rng_state. Call AFTER model/optimizer are restored."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and len(state["torch_cuda"]) > 0:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


class MetricsLogger:
    """Append-only JSONL metrics log: one JSON object per line.

    Why JSONL and not a rewritten JSON blob / CSV / W&B:
      * append-only survives a mid-write crash — you lose at most one line,
      * no schema commitment — PPO can log 15 metrics, SFT can log 3,
      * trivially parseable later: [json.loads(l) for l in open(path)].
    W&B can be added as a *mirror*; analysis must never depend on a service.
    """

    def __init__(self, path: str | Path, config_dict: Optional[dict] = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # First line records the config: the metrics file is self-describing.
        if config_dict is not None:
            self._write({"_type": "config", **config_dict})

    def log(self, step: int, **metrics: float) -> None:
        # float() guards against logging tensors: json.dumps(tensor) either
        # crashes or (worse) stringifies into unparseable "tensor(2.31)".
        clean = {k: float(v) for k, v in metrics.items()}
        self._write({"step": int(step), "time": time.time(), **clean})

    def _write(self, obj: dict) -> None:
        # Open per write: slower (irrelevant at our logging cadence) but the
        # file is always complete on disk — no buffered tail lost to a crash.
        with open(self.path, "a") as f:
            f.write(json.dumps(obj) + "\n")


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------
# A checkpoint must contain everything with state that EVOLVES during training:
#   1. model parameters          (state_dict — never the pickled module)
#   2. optimizer state           (AdamW's per-parameter m and v moments; resuming
#                                 without them resets adaptive LRs -> loss spike
#                                 indistinguishable from a real pathology)
#   3. LR scheduler state        (or the LR silently restarts its schedule)
#   4. progress counters         (step; later: epoch, seen-example count)
#   5. RNG states                (see get_rng_state)
# Plus the config, so the artifact is self-describing.


def save_checkpoint(
    directory: str | Path,
    step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any] = None,
    config_dict: Optional[dict] = None,
    keep_last: int = 2,
) -> Path:
    """Atomically write `step_{step}.pt` and rotate old checkpoints.

    Atomicity: Colab can die DURING torch.save, leaving a torn file that
    overwrote your only good checkpoint. Fix: write to a temp name, then
    os.replace() — an atomic rename on POSIX. The final path always points to
    a complete file (old or new), never a partial one.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    payload = {
        "step": step,
        "model": model.state_dict(),        # tensors only; survives refactors
        "optimizer": optimizer.state_dict(),  # ~2x model size (Adam m and v)
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "rng": get_rng_state(),
        "config": config_dict,
    }

    final = directory / f"step_{step}.pt"
    tmp = directory / f"step_{step}.pt.tmp"
    torch.save(payload, tmp)
    os.replace(tmp, final)  # atomic on POSIX filesystems

    # Rotation: keep the newest `keep_last`. N=2 so corruption of the newest
    # (e.g. Drive sync hiccup) still leaves one good checkpoint.
    ckpts = sorted(directory.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    for old in ckpts[:-keep_last]:
        old.unlink()
    return final


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    device: str = "cpu",
    restore_rng: bool = True,
) -> int:
    """Restore state in-place; returns the step to resume FROM.

    map_location: a checkpoint saved on GPU loads onto CPU (or a different
    GPU index) only if we remap tensor storage — forgetting this is the
    classic "works on the machine that saved it" crash.

    weights_only=False: our payload contains RNG states and config dicts,
    not just tensors, so we opt out of the tensors-only fast path. Safe here
    because we only ever load checkpoints this project wrote.
    """
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"])
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and payload["scheduler"] is not None:
        scheduler.load_state_dict(payload["scheduler"])
    if restore_rng:
        set_rng_state(payload["rng"])
    return payload["step"]


def latest_checkpoint(directory: str | Path) -> Optional[Path]:
    """Newest checkpoint in a run directory, or None. Used by --resume."""
    ckpts = sorted(
        Path(directory).glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1])
    )
    return ckpts[-1] if ckpts else None
