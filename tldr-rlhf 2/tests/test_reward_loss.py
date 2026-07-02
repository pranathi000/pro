"""Bradley-Terry loss invariants (DESIGN.md 5.2)."""

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reward.loss import bradley_terry_loss  # noqa: E402


def test_equal_rewards_give_log2():
    """r_c == r_r => P(preferred) = 0.5 => loss = log 2. The init invariant:
    a freshly initialized RM (rewards ~ 0) must start near 0.693."""
    r = torch.randn(16)
    loss, m = bradley_terry_loss(r, r.clone())
    assert abs(loss.item() - math.log(2)) < 1e-6
    assert m["accuracy"] == 0.0  # margin > 0 strictly — ties count as wrong


def test_swap_symmetry():
    """Swapping chosen<->rejected must flip margin sign; the swapped loss is
    -logsigmoid(-m). A pairing/alignment bug typically breaks this symmetry."""
    rc, rr = torch.randn(32), torch.randn(32)
    loss_fwd, _ = bradley_terry_loss(rc, rr)
    loss_swp, _ = bradley_terry_loss(rr, rc)
    m = rc - rr
    expect_fwd = -torch.nn.functional.logsigmoid(m).mean()
    expect_swp = -torch.nn.functional.logsigmoid(-m).mean()
    assert torch.allclose(loss_fwd, expect_fwd, atol=1e-6)
    assert torch.allclose(loss_swp, expect_swp, atol=1e-6)


def test_shift_invariance():
    """Adding a constant to ALL rewards changes nothing — only differences
    are identified. (Why absolute reward scale is meaningless to PPO.)"""
    rc, rr = torch.randn(32), torch.randn(32)
    l1, _ = bradley_terry_loss(rc, rr)
    l2, _ = bradley_terry_loss(rc + 100.0, rr + 100.0)
    assert torch.allclose(l1, l2, atol=1e-5)


def test_extreme_margins_stable():
    """logsigmoid must not produce inf/nan at margins where naive
    log(sigmoid(x)) underflows (sigmoid(-100) == 0.0 in fp32)."""
    loss, _ = bradley_terry_loss(torch.tensor([-100.0]), torch.tensor([100.0]))
    assert torch.isfinite(loss)
    assert abs(loss.item() - 200.0) < 1e-3  # -logsigmoid(-200) ~= 200


if __name__ == "__main__":
    for fn in (test_equal_rewards_give_log2, test_swap_symmetry,
               test_shift_invariance, test_extreme_margins_stable):
        fn(); print(f"PASS {fn.__name__}")
