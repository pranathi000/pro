# DPO: dissolving the reward model into the policy

## 1. Start from the RLHF objective

RLHF-with-PPO optimizes, for a given reward r and reference policy π_ref:

    max_π  E_{x, y~π}[ r(x,y) ] − β · KL( π(·|x) ‖ π_ref(·|x) )

The KL term exists because r is a learned *proxy*, trustworthy only near the
distribution it was trained on; β prices the drift.

## 2. The closed-form optimum

This objective has an exact solution (standard result; take the functional
derivative and normalize):

    π*(y|x) = (1/Z(x)) · π_ref(y|x) · exp( r(x,y) / β )
    Z(x)    = Σ_y π_ref(y|x) exp( r(x,y)/β )

Intuition: reweight the reference by exponentiated reward. Z(x) sums over all
possible completions — astronomically intractable, which is why this formula
alone doesn't give you a sampler, and why PPO exists. But…

## 3. Invert, substitute, watch Z cancel

Solve the optimum for r:

    r(x,y) = β · log( π*(y|x) / π_ref(y|x) ) + β · log Z(x)

Plug into Bradley–Terry, which only ever sees the *difference* of rewards of
two completions of the SAME x — so β·log Z(x) appears in both terms and cancels:

    P(y_c ≻ y_r) = σ( β·[ log π(y_c|x)/π_ref(y_c|x) − log π(y_r|x)/π_ref(y_r|x) ] )

Negative log-likelihood = the DPO loss (`src/dpo/loss.py`):

    L = −E[ log σ( β·( (log π_c − log π_ref,c) − (log π_r − log π_ref,r) ) ) ]

The quantity β·log(π/π_ref) is the **implicit reward**: DPO trains the policy
to BE its own reward model. Same preference data, same BT statistics, no RM,
no rollouts, no value function.

## 4. The hand-worked example (tests/test_dpo_loss.py)

β = 0.5, two examples of sequence logprobs (sums over completion tokens!):

| | π_c | π_ref,c | π_r | π_ref,r | margin |
|---|---|---|---|---|---|
| ex0 | −2.0 | −2.5 | −4.0 | −3.0 | 0.5·((−2.0+2.5)−(−4.0+3.0)) = **+0.75** |
| ex1 | −6.0 | −5.0 | −3.0 | −3.5 | 0.5·((−6.0+5.0)−(−3.0+3.5)) = **−0.75** |

    −log σ(+0.75) = log(1+e^{−0.75}) = 0.386912…
    −log σ(−0.75) = log(1+e^{+0.75}) = 1.136912…
    L = (0.386912 + 1.136912)/2 = **0.761912…**

## 5. What to know cold

- **Sum, not mean, of token logprobs.** log π(y|x) = Σ_t log π(y_t|·) by the
  chain rule. Averaging silently redefines β per sequence length (risk R6).
- **β ↔ KL coefficient.** Same knob as PPO's kl_coef, enforced implicitly.
  Low β ⇒ the implicit reward can be satisfied far from π_ref ⇒ degeneration.
- **Why chosen logprobs can FALL.** The loss touches only the margin. Making
  π(y_r) collapse faster than π(y_c) satisfies it perfectly — probability mass
  leaks to sequences that are neither chosen nor rejected. We log both sides
  separately to watch it happen (expected finding, DESIGN.md 5.3).
- **What DPO gives up vs PPO.** No exploration: it can only reweight responses
  present in the data, never discover better ones from its own samples; and
  the implicit reward is never queried on-policy, so overoptimization looks
  different (margin up, quality sideways) rather than classic reward hacking.
