"""GAE vs a hand-computed 3-step episode (DESIGN.md M4.1).
Worked in docs/derivations/ppo.md §3; recomputed here digit by digit."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ppo.gae import compute_gae, whiten  # noqa: E402


def test_hand_computed_gae():
    """One episode of 3 response tokens. gamma=1, lam=0.5.
      rewards = [0, 0, 1]  (sparse task reward at the end)
      values  = [0.5, 0.8, 0.2]
    deltas (delta_t = r_t + V_{t+1} - V_t; no bootstrap past the end):
      d2 = 1 + 0    - 0.2 = 0.8
      d1 = 0 + 0.2  - 0.8 = -0.6
      d0 = 0 + 0.8  - 0.5 = 0.3
    advantages right-to-left (A_t = d_t + gamma*lam*A_{t+1}):
      A2 = 0.8
      A1 = -0.6 + 0.5*0.8  = -0.2
      A0 = 0.3  + 0.5*-0.2 = 0.2
    returns = A + V = [0.7, 0.6, 1.0]
    """
    rewards = torch.tensor([[0.0, 0.0, 1.0]])
    values = torch.tensor([[0.5, 0.8, 0.2]])
    mask = torch.ones(1, 3)
    adv, ret = compute_gae(rewards, values, mask, gamma=1.0, lam=0.5)
    assert torch.allclose(adv, torch.tensor([[0.2, -0.2, 0.8]]), atol=1e-6), adv
    assert torch.allclose(ret, torch.tensor([[0.7, 0.6, 1.0]]), atol=1e-6), ret


def test_no_credit_flows_through_padding():
    """Row 0's episode ends at t=1; positions 2+ are padding. Its advantages
    must be identical whether or not garbage rewards/values sit in the padded
    tail — credit must not leak backward across episode boundaries."""
    mask = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    rewards_clean = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
    values_clean = torch.tensor([[0.3, 0.1, 0.0, 0.0]])
    rewards_dirty = torch.tensor([[0.0, 1.0, 99.0, -99.0]])
    values_dirty = torch.tensor([[0.3, 0.1, 50.0, -50.0]])
    a1, _ = compute_gae(rewards_clean, values_clean, mask, 1.0, 0.95)
    a2, _ = compute_gae(rewards_dirty, values_dirty, mask, 1.0, 0.95)
    assert torch.allclose(a1 * mask, a2 * mask, atol=1e-5), (a1, a2)
    assert (a1[:, 2:] == 0).all()


def test_whiten_masked_stats():
    """Whitening statistics must come from REAL positions only: garbage in
    padded positions must not shift the normalized values."""
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
    x1 = torch.tensor([[1.0, 2.0, 3.0, 0.0]])
    x2 = torch.tensor([[1.0, 2.0, 3.0, 1e6]])
    assert torch.allclose(whiten(x1, mask), whiten(x2, mask), atol=1e-4)
    w = whiten(x1, mask)
    assert abs(float((w * mask).sum())) < 1e-5           # ~zero mean on real tokens


if __name__ == "__main__":
    for fn in (test_hand_computed_gae, test_no_credit_flows_through_padding,
               test_whiten_masked_stats):
        fn(); print(f"PASS {fn.__name__}")
