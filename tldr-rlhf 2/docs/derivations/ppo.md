# PPO for language models: every component justified by the failure it fixes

The honest way to understand PPO is as a stack of patches, each fixing a
specific failure of something simpler. This document walks the stack.

## 0. Setup: language generation as RL

State s_t = prompt + tokens generated so far; action a_t = next token; policy
π_θ(a_t|s_t) = the LM's softmax; episode = one response; reward = KL-shaped
per-token penalty plus a scalar task score at the final token (rollout.py).

## 1. REINFORCE, and why it fails

    ∇J = E[ Σ_t ∇log π(a_t|s_t) · R ]

Unbiased — and unusable: R's variance across sampled responses swamps the
signal (every gradient step is mostly luck). **Patch 1: baseline.** Subtract
any action-independent b(s): still unbiased, hugely less variance. The best
practical b is a learned value function V(s) — hence the value head.

## 2. Advantages, and the bias-variance dial (GAE)

A_t = "how much better was this token than expected" = R_t − V(s_t) (Monte
Carlo, high variance) or δ_t = r_t + γV(s_{t+1}) − V(s_t) (one-step TD, biased
by V's errors). **Patch 2: GAE** interpolates with λ:

    A_t = Σ_k (γλ)^k δ_{t+k}

λ=1 → MC; λ=0 → TD. λ≈0.95: mostly-MC with the worst variance clipped.

### Hand example (tests/test_gae.py), γ=1, λ=0.5
rewards [0, 0, 1], values [0.5, 0.8, 0.2], no bootstrap past the end:

    δ2 = 1 + 0   − 0.2 = 0.8
    δ1 = 0 + 0.2 − 0.8 = −0.6
    δ0 = 0 + 0.8 − 0.5 = 0.3
    A2 = 0.8;  A1 = −0.6 + 0.5·0.8 = −0.2;  A0 = 0.3 + 0.5·(−0.2) = 0.2
    returns = A + V = [0.7, 0.6, 1.0]  (the critic's regression targets)

## 3. Sample reuse, and why it needs a ratio

Rollouts are expensive (a full generation pass). We want several gradient
epochs per rollout — but after one update the data is off-policy. **Patch 3:
importance weighting.** ratio_t = π_new(a_t)/π_old(a_t) corrects the
expectation. New failure: ratios compound and explode. **Patch 4: clipping.**

    L = −E[ min( ratio·A, clip(ratio, 1−ε, 1+ε)·A ) ]

Taking the min against the clipped term zeroes the gradient exactly when the
update would push the ratio further outside the band *in the direction that
improves the objective* — removing the incentive, not the possibility. A
first-order trust region: TRPO's idea at 1% of the machinery.

## 4. The KL penalty: a different job than clipping

Clipping limits each UPDATE relative to the rollout policy. Nothing limits
total drift from the SFT REFERENCE across hundreds of iterations — and the
reward model is only trustworthy near the SFT distribution. **Patch 5:**
per-token reward −β_kl·(log π − log π_ref). Two mechanisms, two timescales:
clip = local stability; KL-in-reward = global anchor. Deleting the KL term
(runnable: `--kl-coef 0.0`) produces visible reward hacking on the testbed.

## 5. The critic's own patches

Value targets shift between epochs over one rollout ⇒ value clipping (PPO2
recipe) stops the critic chasing its tail. Health gauge: explained variance
(1 good, ≤0 = the baseline is hurting, risk R9).

## 6. LM-specific implementation truths (each one is a test or an assert)

- The ratio compares UNTEMPERED logprobs; temperature is exploration only.
  Old logprobs come from a re-forward, not from sampling (test_ppo_ratio).
- ratio ≡ 1 at step 0 — hard assert; if it fails, generation and training
  disagree about padding/positions/dtype (R7).
- Advantages are whitened with MASKED statistics; credit must not flow
  through padding (test_gae).
- γ = 1 inside a response: discounting within a sentence answers no
  engineering question.

## 7. Why keep PPO at all when DPO is simpler? (interview closer)

PPO explores: it optimizes against *its own samples*, so it can find behaviors
not present in any preference pair — and, symmetrically, it can find the
reward model's blind spots (hacking). DPO is bounded by its dataset. On-policy
RL remains the tool when you have a queryable reward and want to exceed the
data; DPO when you have fixed pairs and want stability. Our evaluation
compares exactly this trade.
