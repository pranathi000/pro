# Bradley–Terry: from "humans pick A over B" to a trainable loss

## 1. The modeling assumption

We assume each summary y (of prompt x) has a scalar quality r(x, y), and that a
human comparing two summaries chooses noisily according to the *difference*:

    P(y_a ≻ y_b | x) = σ(r(x, y_a) − r(x, y_b)),     σ(z) = 1/(1+e^{−z})

Why this form? We want: 50/50 when qualities are equal; probability → 1 as the
gap grows; smooth in between. The sigmoid of the difference is the simplest
function with those properties, and it is equivalent to assuming each judgment
adds Gumbel noise to each true quality and picks the max (the Luce/BT model).

What it buys us: it converts *ordinal* data (choices) into a *cardinal* signal
(a scalar reward) that PPO can optimize.

What it assumes (and what breaks): preferences are transitive on average and
one-dimensional. Real preferences are neither, entirely — annotators disagree
(~30% of the time on this dataset), which is why RM accuracy ceilings out
around 70% no matter the model size. Chasing past the ceiling = fitting noise.

## 2. Maximum likelihood

Dataset: triples (x, y_c, y_r) with y_c the human-chosen one. Likelihood of one
observation under the model: σ(r_c − r_r). Negative log-likelihood over the data:

    L(θ) = −E[ log σ( r_θ(x, y_c) − r_θ(x, y_r) ) ]

That single line is `src/reward/loss.py`.

## 3. Properties you should be able to state cold

- **Shift invariance.** r → r + c changes nothing: only differences are
  identified. Absolute reward scale is meaningless (so PPO whitens; so reward
  scales across checkpoints are incomparable).
- **Loss at initialization.** r ≈ 0 everywhere ⇒ L = log 2 ≈ 0.693. A fresh RM
  not starting there has a wiring bug (tested).
- **Gradient.** dL/d(margin) = −σ(−margin): the gradient is largest for pairs
  the model ranks *most wrongly*, and decays to zero for confidently-correct
  pairs. BT is self-focusing on hard pairs — also why label noise hurts: noisy
  pairs stay "hard" forever and dominate late training (the overfitting route).
- **Stability.** Use logsigmoid, never log(σ(x)): σ(−100) is exactly 0.0 in
  fp32 and its log is −inf.
