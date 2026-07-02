"""M0.1 acceptance test: kill-and-resume equals never-interrupted.

THE IDEA
--------
Run A: train a tiny model for 60 steps straight, record every loss.
Run B: train 30 steps, checkpoint, THROW EVERYTHING AWAY (simulated Colab
death), rebuild from code + checkpoint, train 30 more, record losses.
Pass criterion: A and B produce the same loss sequence (float tolerance).

Every piece of state the checkpoint must carry is deliberately exercised:
  * AdamW moments  -> resuming without them changes post-resume losses
  * RNG state      -> batch order below is drawn from torch's RNG each step,
                      so a forgotten RNG restore changes the data sequence
  * step counter   -> off-by-one shows up as shifted curves
A test that couldn't fail wouldn't prove anything: each assertion here is
wired to a specific known failure mode (DESIGN.md risk R11).

Runs on CPU in a few seconds: infrastructure tests must be cheap enough to
run before every real training launch.
"""

import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.logging_utils import (  # noqa: E402
    latest_checkpoint,
    load_checkpoint,
    save_checkpoint,
    set_seed,
)

DIM, N_EXAMPLES, BATCH, TOTAL_STEPS, KILL_AT = 16, 256, 32, 60, 30


def build():
    """Model + optimizer from scratch — mirrors real resume, where objects are
    rebuilt from code/config and only their STATE comes from the checkpoint."""
    model = nn.Sequential(nn.Linear(DIM, 32), nn.Tanh(), nn.Linear(32, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    return model, opt


def make_data():
    """Fixed synthetic regression task (X: [N, DIM], y: [N, 1]).
    Generated under seed 0, separate from the training seed, so the DATASET is
    identical across runs while training-time randomness stays under test."""
    g = torch.Generator().manual_seed(0)
    X = torch.randn(N_EXAMPLES, DIM, generator=g)
    w = torch.randn(DIM, 1, generator=g)
    return X, X @ w + 0.1 * torch.randn(N_EXAMPLES, 1, generator=g)


def train_steps(model, opt, X, y, n_steps):
    """n_steps of minibatch SGD. Batch indices come from torch.randint —
    consuming the global RNG every step ON PURPOSE (see module docstring)."""
    losses = []
    for _ in range(n_steps):
        idx = torch.randint(0, N_EXAMPLES, (BATCH,))  # RNG-dependent batch
        loss = nn.functional.mse_loss(model(X[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def test_resume_matches_uninterrupted(tmp_path):
    X, y = make_data()

    # --- Run A: never interrupted ------------------------------------------
    set_seed(123)
    model, opt = build()
    losses_a = train_steps(model, opt, X, y, TOTAL_STEPS)

    # --- Run B: killed at KILL_AT, resumed ----------------------------------
    set_seed(123)
    model, opt = build()
    losses_b = train_steps(model, opt, X, y, KILL_AT)
    save_checkpoint(tmp_path, KILL_AT, model, opt)

    del model, opt  # simulate process death: nothing survives in memory

    model, opt = build()  # fresh objects, wrong weights, empty Adam state
    step = load_checkpoint(latest_checkpoint(tmp_path), model, opt)
    assert step == KILL_AT
    losses_b += train_steps(model, opt, X, y, TOTAL_STEPS - KILL_AT)

    # --- The pass criterion --------------------------------------------------
    # Identical up to float tolerance. We do NOT demand bit-exactness: on GPU,
    # atomic-add ordering makes that a stronger condition than resumability
    # (DESIGN.md M0.1). On CPU these match exactly; tolerance keeps the test
    # honest if it ever runs elsewhere.
    assert len(losses_a) == len(losses_b) == TOTAL_STEPS
    for i, (a, b) in enumerate(zip(losses_a, losses_b)):
        assert abs(a - b) < 1e-6, f"diverged at step {i}: {a} vs {b}"


def test_resume_without_rng_diverges(tmp_path):
    """Negative control: prove the test CAN fail. Restoring everything except
    RNG state must change post-resume batches, hence losses. If this test ever
    passes with restore_rng=False, the positive test above is vacuous."""
    X, y = make_data()

    set_seed(123)
    model, opt = build()
    losses_a = train_steps(model, opt, X, y, TOTAL_STEPS)

    set_seed(123)
    model, opt = build()
    train_steps(model, opt, X, y, KILL_AT)
    save_checkpoint(tmp_path, KILL_AT, model, opt)
    del model, opt

    set_seed(999)  # a resumed Colab process has a different RNG history
    model, opt = build()
    load_checkpoint(latest_checkpoint(tmp_path), model, opt, restore_rng=False)
    losses_b = train_steps(model, opt, X, y, TOTAL_STEPS - KILL_AT)

    post_a = losses_a[KILL_AT:]
    assert any(abs(a - b) > 1e-8 for a, b in zip(post_a, losses_b)), (
        "runs matched without RNG restore — the positive test proves nothing"
    )


if __name__ == "__main__":
    import tempfile

    for fn in (test_resume_matches_uninterrupted, test_resume_without_rng_diverges):
        with tempfile.TemporaryDirectory() as d:
            fn(Path(d))
        print(f"PASS {fn.__name__}")
