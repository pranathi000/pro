# DESIGN.md — TL;DR-RLHF: A Complete Post-Training Pipeline in Plain PyTorch

> **Status: FROZEN.** This is the founding specification. Implementation follows this document.
> Deviations are allowed only with a written note in `docs/lab-notes/` explaining what changed and why.

---

## 1. Project Vision

### What problem this project solves

Most people who "know RLHF" know it through library calls: `PPOTrainer(...)`, `DPOTrainer(...)`. They can run the pipeline but cannot explain what happens inside it — why PPO needs a value function, why the reference model must be frozen, why reward models develop length bias, why DPO can *decrease* the probability of preferred responses. This project closes that gap by implementing the complete post-training pipeline — SFT, Reward Modeling, DPO, PPO, and comparative evaluation — in plain PyTorch, on one coherent task, with every algorithm written and understood line by line.

### Why this project exists

It exists as preparation for post-training engineering interviews, built around one test: *an interviewer opens any file in this repository and asks "explain this."* Every function, tensor shape, loss term, and hyperparameter must be explainable from first principles because the author wrote it, tested it, watched it fail, and fixed it.

It also exists as a corrective to a previous project that failed for a specific reason: mixed unrelated datasets, no hypotheses, no way to tell whether bad results meant bad code or bad experimental design. This project is designed so that **debugging teaches RLHF instead of exposing design flaws**. Every dataset is chosen for a stated reason. Every experiment has a hypothesis and a correctness gate. Every predictable failure mode is written down *before* implementation (Section 6), so when it happens, it is a lesson, not a crisis.

### Why it is valuable for understanding RLHF

The four stages are not four separate techniques; they are one argument:

1. **SFT** teaches the model the task format, but imitation cannot express "better vs. worse."
2. **Reward Modeling** converts human preferences into a scalar signal (Bradley-Terry), but a scalar proxy is exploitable.
3. **PPO** optimizes the policy against that proxy under a KL constraint — powerful, unstable, and prone to reward hacking.
4. **DPO** dissolves the RM+RL machinery into a single supervised loss — simpler and more stable, with its own subtle failure modes.

Implementing all four on the *same data* is the only way to compare them honestly. The evaluation stage then confronts the hardest question in the field: how do you judge alignment methods when your judge (the reward model) was itself one of the training signals?

### Why the scope is intentionally limited

- **One model (GPT-2 124M).** Small enough that PPO's three resident models fit a free Colab T4; large enough to be a real pretrained LM. Scale adds engineering (FSDP, LoRA, offloading) that obscures the algorithms — that engineering is *documented* in the README ("what changes at 7B"), not built.
- **One task (Reddit TL;DR summarization).** One data distribution flows through SFT → RM → DPO → PPO → eval. This is the single most important design decision (Section 4).
- **No production machinery.** No serving, no Docker, no multi-GPU, no config frameworks, no UI. Every line of code in the repo should be defensible as "this teaches or verifies something about RLHF."
- **One controlled exception:** an IMDB sentiment testbed used purely as a PPO correctness instrument (Section 5.4). It is a unit test with a GPU, not a second research task.

The scope rule, stated once: **depth over surface area.** A small pipeline fully understood beats a large pipeline partially understood, in interviews and everywhere else.

---

## 2. Repository Architecture

```
tldr-rlhf/
├── README.md
├── DESIGN.md                  # this document
├── requirements.txt
├── docs/
│   ├── derivations/           # handwritten math: bradley_terry.md, dpo.md, ppo.md
│   └── lab-notes/             # dated experiment logs, including failures
├── configs/
│   └── *.py                   # plain dataclasses: sft.py, reward.py, dpo.py, ppo.py
├── src/
│   ├── common/
│   │   ├── logprobs.py        # per-token log-prob extraction & sequence summation
│   │   ├── generation.py      # sampling loop with logprob capture
│   │   ├── masking.py         # prompt/completion masks, padding handling
│   │   └── logging_utils.py   # metric logging, checkpointing, seeding
│   ├── data/
│   │   ├── tldr.py            # SFT dataset: filtering, prompt template, tokenization
│   │   ├── comparisons.py     # preference pairs for RM/DPO
│   │   └── imdb_testbed.py    # PPO sanity-check task
│   ├── sft/
│   │   └── train.py           # masked-loss SFT training loop
│   ├── reward/
│   │   ├── model.py           # GPT-2 backbone + scalar head
│   │   ├── loss.py            # Bradley-Terry loss
│   │   └── train.py
│   ├── dpo/
│   │   ├── loss.py            # DPO loss, standalone and unit-testable
│   │   └── train.py
│   ├── ppo/
│   │   ├── rollout.py         # generation + logprob/value capture
│   │   ├── gae.py             # advantage estimation
│   │   ├── loss.py            # clipped surrogate + value loss + KL penalty
│   │   └── train.py
│   └── evaluation/
│       ├── metrics.py         # win rate, KL-from-SFT, length, distinct-n
│       └── compare.py         # SFT vs DPO vs PPO harness
├── tests/
│   ├── test_masking.py
│   ├── test_logprobs.py
│   ├── test_reward_loss.py
│   ├── test_dpo_loss.py       # verified against a hand-computed example
│   └── test_ppo_ratio.py      # ratio ≈ 1 at step 0
└── scripts/
    ├── train_sft.py  train_rm.py  train_dpo.py  train_ppo.py  evaluate.py
```

### Folder-by-folder rationale

**`docs/derivations/`** — Why: an interviewer asking "derive the DPO loss" should find it already written in the author's own words; writing the derivation *before* implementing the loss is also the project's method for ensuring understanding precedes code. Must NOT contain: code, copied paper text. Depends on: nothing.

**`docs/lab-notes/`** — Why: the project's scientific memory. Each training run gets a dated entry: hypothesis, config, curves, what broke, diagnosis. Failure entries are *more* valuable than success entries — they are the interview material. Must NOT contain: polished marketing prose; these are honest notes. Depends on: nothing.

**`configs/`** — Why: every experiment must be reproducible from a config; plain dataclasses keep configuration readable and greppable. Must NOT contain: logic, Hydra/YAML frameworks, "flexible" abstraction. Depends on: nothing (leaf node — everything imports configs, configs import nothing).

**`src/common/`** — Why: the three most bug-prone operations in RLHF (logprob extraction, generation, masking) are needed by every downstream stage. Centralizing them means they are written once, unit-tested once, and trusted everywhere; a masking bug fixed here is fixed in SFT, DPO, and PPO simultaneously. This directory is the direct answer to the previous project's failure. Must NOT contain: anything algorithm-specific (no SFT/DPO/PPO logic), anything untested. Depends on: only PyTorch/HF model interfaces.

**`src/data/`** — Why: dataset loading, filtering, and prompt templating are experimental decisions, not incidental plumbing; isolating them makes the "one task, one template" rule auditable. Must NOT contain: training logic, tokenizer hacks scattered per-stage (the prompt template is defined exactly once, in `tldr.py`, and imported everywhere). Depends on: `configs`, HF `datasets`.

**`src/sft/`, `src/reward/`, `src/dpo/`, `src/ppo/`** — Why: one directory per algorithm, so an interviewer finds any algorithm in ten seconds. Each stage separates *loss* (pure, tensor-in tensor-out, unit-testable) from *training loop* (I/O, batching, logging). Deliberate decision: **no shared `BaseTrainer` class.** The training loops will contain duplicated boilerplate, and that is correct — each loop stays readable top-to-bottom, and the algorithms' real differences aren't hidden under an inheritance hierarchy. Must NOT contain: cross-imports between algorithm directories (DPO must never import from PPO; anything both need moves to `common/`). Depends on: `common`, `data`, `configs`.

**`src/evaluation/`** — Why: evaluation is a first-class stage with its own failure modes (judge circularity, Section 5.5), not an afterthought at the bottom of a training script. Must NOT contain: training code. Depends on: `common`, the reward model for judging.

**`tests/`** — Why: these are *math-verification* tests, the repo's strongest credibility signal. Each guards a specific known failure mode from the risk register (Section 6). Must NOT contain: coverage-padding boilerplate; every test must correspond to a real, named bug class. Depends on: `src/common` and the loss modules.

**`scripts/`** — Why: thin entry points (parse config → call trainer) so there is exactly one obvious way to run each stage. Must NOT contain: logic; if a script exceeds ~40 lines, its logic belongs in `src/`. Depends on: everything above.

Dependency direction is strictly one-way: `scripts → src/{algorithms,evaluation} → src/{common,data} → configs`. No cycles, no sideways imports between algorithms.

---

## 3. Development Roadmap

Fourteen milestones, each 2–4 days at 20+ hrs/week (~9 weeks with slack). The repository is coherent and presentable at every milestone boundary.

### Milestone 0.1 — Repository bootstrap & experiment infrastructure
- **Objective:** Skeleton repo, config dataclasses, seeding, metric logging, checkpoint save/resume to Google Drive (Colab sessions die; every training loop must be resumable from day one).
- **Concepts:** Reproducibility (what `torch.manual_seed` does and doesn't guarantee), checkpoint contents (model + optimizer + step + RNG state), why optimizer state matters for resumption.
- **Files:** repo skeleton, `configs/*.py`, `src/common/logging_utils.py`.
- **Expected output:** A dummy loop that logs metrics, checkpoints, is killed, and resumes bit-exact.
- **Completion criteria:** Kill-and-resume test passes; a fresh Colab session reproduces identical loss values from a seed.
- **Interview questions to answer afterwards:** What must a checkpoint contain for exact resumption? Why is `torch.manual_seed` insufficient for full determinism on GPU?

### Milestone 0.2 — Data pipeline
- **Objective:** Load and inspect TL;DR SFT data and preference comparisons; implement filtering, the (single, canonical) prompt template, and tokenization.
- **Concepts:** Why prompt-template consistency across all stages is non-negotiable; GPT-2's missing pad token and the pad=EOS convention; truncation strategy (truncate the *post*, never the summary).
- **Files:** `src/data/tldr.py`, `src/data/comparisons.py`.
- **Expected output:** A data-inspection notebook/section in lab notes: length histograms, 20 decoded examples read by eye, subsample sizes fixed (~30k SFT, ~50k pairs).
- **Completion criteria:** Decoded batches are visually correct; no example exceeds 1024 tokens; template matches the Stiennon et al. format.
- **Interview questions:** Why must the SFT prompt template match the format preferences were collected under? What breaks if you truncate from the right?

### Milestone 0.3 — Core tensor utilities (the bug-prevention milestone)
- **Objective:** Implement and unit-test per-token logprob extraction (including the logits/labels off-by-one), prompt/completion masking, and a sampling generation loop that records logprobs.
- **Concepts:** `gather` for selecting token logprobs, why logits at position *t* predict token *t+1*, attention mask vs. loss mask (different objects, different purposes), sampling vs. greedy decoding.
- **Files:** `src/common/{logprobs,masking,generation}.py`, `tests/test_logprobs.py`, `tests/test_masking.py`.
- **Expected output:** Tests where logprobs computed via the utility match a manual per-token computation on a tiny hand-built example.
- **Completion criteria:** All tests pass; generation utility's captured logprobs match a re-forward of the generated sequence (this exact property later becomes the PPO ratio check).
- **Interview questions:** Walk through shapes from `input_ids [B, T]` to sequence logprob `[B]`. Where is the off-by-one and why does it exist?

### Milestone 1.1 — SFT training loop
- **Objective:** Masked-loss SFT: cross-entropy on completion tokens only.
- **Concepts:** Why prompt tokens are masked (and what a model trained without masking learns instead), label shifting, `ignore_index=-100`, LR warmup, gradient clipping.
- **Files:** `src/sft/train.py`, `scripts/train_sft.py`.
- **Expected output:** The overfit-one-batch test: loss → ~0 on a single repeated batch.
- **Completion criteria:** One-batch overfit passes; a short real run shows held-out loss decreasing.
- **Interview questions:** Why mask the prompt? What does the one-batch overfit test prove and not prove?

### Milestone 1.2 — SFT full run & evaluation baseline
- **Objective:** Full SFT run; build the fixed 20-prompt qualitative suite used at every subsequent stage; ROUGE-L sanity band.
- **Concepts:** Perplexity, early stopping, why ROUGE is a sanity check rather than an objective, qualitative eval discipline.
- **Files:** `src/evaluation/metrics.py` (first pieces), lab-notes entry with curves and samples.
- **Expected output:** An SFT checkpoint that produces recognizable TL;DR-style summaries; base-vs-SFT samples side by side.
- **Completion criteria:** Held-out perplexity clearly below base GPT-2's on this format; author judges ≥15/20 fixed-prompt outputs to be on-task summaries.
- **Interview questions:** How do you know SFT worked without a benchmark score? What would over-training look like here?

### Milestone 2.1 — Reward model architecture & loss
- **Objective:** GPT-2 backbone (initialized from the SFT checkpoint) + scalar head reading the last non-padding token; Bradley-Terry loss, derived in `docs/derivations/bradley_terry.md` *before* coding.
- **Concepts:** Bradley-Terry model from first principles; why the reward reads the last real token (and the padded-position bug); why SFT initialization beats base initialization.
- **Files:** `src/reward/{model,loss}.py`, `tests/test_reward_loss.py`, derivation doc.
- **Expected output:** Loss verified symmetric under chosen/rejected swap; last-token indexing verified by decoding the selected token.
- **Completion criteria:** Unit tests pass, including a batch with heterogeneous padding lengths.
- **Interview questions:** Derive Bradley-Terry from "preference probability depends on reward difference." Why a scalar and what does that assume about human preferences?

### Milestone 2.2 — Reward model training & analysis
- **Objective:** Train the RM; analyze it honestly.
- **Concepts:** The accuracy ceiling (~70%, set by inter-annotator agreement — an RM at 68% may be near-optimal); length bias measurement; overfitting within one epoch.
- **Files:** `src/reward/train.py`, lab-notes entry with accuracy curve, reward-vs-length correlation, margin histogram.
- **Expected output:** Held-out accuracy in the 62–70% band; 100% accuracy on a hand-built 20-pair trivial set (real summary vs. gibberish); measured length-bias coefficient, reported not hidden.
- **Completion criteria:** Trivial-set accuracy 100% (if not, the code is wrong — non-negotiable gate); held-out accuracy > 60%.
- **Interview questions:** Why does RM accuracy saturate near annotator agreement? Where does length bias come from and why does it matter for PPO later?

### Milestone 3.1 — DPO loss & verification
- **Objective:** Derive DPO in `docs/derivations/dpo.md` (closed-form solution of the KL-constrained objective + Bradley-Terry substitution), then implement the loss as a pure function.
- **Concepts:** Implicit reward `β·log(π/π_ref)`; why token logprobs are *summed*, not averaged; the role of β.
- **Files:** `src/dpo/loss.py`, `tests/test_dpo_loss.py`.
- **Expected output:** Loss matches a fully hand-computed value on a fabricated 2-example batch (worked in the derivation doc).
- **Completion criteria:** Hand-example test passes; gradient-flow test confirms zero gradients reach the reference model.
- **Interview questions:** Derive DPO from the RLHF objective. What silently changes if you average logprobs instead of summing?

### Milestone 3.2 — DPO training & analysis
- **Objective:** Train DPO from the SFT checkpoint (frozen SFT copy as reference); β sweep {0.05, 0.1, 0.5}; log chosen and rejected logprobs *separately*.
- **Concepts:** Margin-vs-absolute-probability optimization — expect to observe chosen-response logprobs *decreasing* while the margin grows; low-β degeneration.
- **Files:** `src/dpo/train.py`, lab-notes entry per β.
- **Expected output:** Rising implicit-reward margins; the chosen-logprob-drop phenomenon captured in curves; qualitative comparison on the fixed prompts.
- **Completion criteria:** Implicit-reward preference accuracy on held-out pairs exceeds the SFT model's; at least one β produces summaries the author judges better than SFT on the fixed suite.
- **Interview questions:** Why can DPO reduce the probability of chosen responses? How does β relate to the KL penalty in PPO?

### Milestone 4.1 — PPO scaffolding
- **Objective:** Rollout collection (generate, capture logprobs/values/rewards), value head on the policy, GAE, clipped surrogate + value loss + per-token KL penalty against the frozen SFT reference. No full training yet.
- **Concepts:** Why REINFORCE's variance forces a value baseline; GAE's bias-variance dial (γ, λ); why the ratio uses *old* rollout logprobs; why KL is needed when the reward is a learned proxy (connect to Stage 2's length bias).
- **Files:** `src/ppo/{rollout,gae,loss}.py`, `tests/test_ppo_ratio.py`, `docs/derivations/ppo.md`.
- **Expected output:** The step-0 invariant: before any update, ratio = 1 for every token (this catches mismatched generation/training settings, the classic PPO bug).
- **Completion criteria:** Ratio test passes; GAE verified against a hand-computed 3-step example.
- **Interview questions:** Why clip the ratio? What breaks if rollout logprobs and training-time logprobs are computed under different padding or precision?

### Milestone 4.2 — PPO on the sentiment testbed (go/no-go gate)
- **Objective:** Run full PPO on IMDB continuation with a frozen off-the-shelf sentiment classifier as reward. Clean, objective reward ⇒ any failure is *our code*.
- **Concepts:** Reward hacking observed live (expect positive-word spam), KL coefficient tuning, entropy monitoring, advantage whitening.
- **Files:** `src/ppo/train.py`, `src/data/imdb_testbed.py`, lab-notes entry with reward/KL/entropy curves and hacked samples.
- **Expected output:** Mean reward climbs decisively; deliberately weakening the KL penalty produces visible reward hacking — captured and documented as a feature of the lab notes.
- **Completion criteria:** Reward reliably increases across ≥2 seeds while KL stays bounded under the tuned coefficient. **PPO does not touch TL;DR until this gate passes.**
- **Interview questions:** How did you know your PPO was correct? Describe reward hacking you personally observed and what suppressed it.

### Milestone 4.3 — PPO on TL;DR with our reward model
- **Objective:** The real experiment: PPO against the Stage-2 RM, from the SFT checkpoint.
- **Concepts:** Optimizing a learned proxy; length drift as a hacking signature (the RM's measured length bias should manifest here — a cross-stage prediction we get to confirm); KL budget as the safety envelope.
- **Files:** config + lab-notes entry; code already exists.
- **Expected output:** RM score up, KL bounded, and a length-distribution plot testing the length-drift prediction.
- **Completion criteria:** RM score improves over SFT on held-out prompts with KL within budget; length drift measured and discussed either way.
- **Interview questions:** Your RM had length bias — what did PPO do with it? How did you choose the KL coefficient?

### Milestone 5.1 — Head-to-head evaluation
- **Objective:** SFT vs DPO vs PPO on ~200 held-out prompts: RM win rates, KL-from-SFT, length distributions, distinct-n diversity, plus a blind self-conducted human eval on 50 samples.
- **Concepts:** Judge circularity — PPO trained *against* the judge, so RM-judged win rates are structurally inflated for PPO; blind evaluation protocol (shuffled, model identity hidden).
- **Files:** `src/evaluation/compare.py`, `scripts/evaluate.py`.
- **Expected output:** A results table plus the circularity analysis; any RM-vs-human disagreement is the headline finding.
- **Completion criteria:** All metrics computed on identical prompt sets with identical sampling settings; blind eval completed before unblinding.
- **Interview questions:** Why is "PPO beats DPO by RM win rate" a suspect claim from this pipeline? How would you evaluate this fairly with a budget?

### Milestone 5.2 — Writeup & repository polish
- **Objective:** README with thesis, headline results, honest limitations, and "what changes at 7B scale" (LoRA, FSDP, vLLM rollouts, RM serving); consolidate lab notes; final pass over derivations.
- **Expected output:** A repository navigable by a stranger in five minutes.
- **Completion criteria:** A dry-run mock interview against the repo: the author explains any file, any tensor shape, any curve without preparation.
- **Interview questions:** All of the above — this milestone *is* the interview rehearsal.

---

## 4. Dataset Design

### The rule this section enforces

The previous project failed by mixing unrelated datasets, making failures unattributable. Therefore: **one task supplies SFT data, preference data, and evaluation prompts.** A dataset lacking any one of the three is disqualified as the spine, however attractive otherwise.

### Candidate comparison

**Candidate A — Reddit TL;DR + human comparisons (`openai/summarize_from_feedback`, Stiennon et al. 2020).** ~120k post/summary pairs for SFT; ~93k human preference comparisons over summaries of the same posts.

**Candidate B — Anthropic HH-RLHF.** ~160k preference pairs over multi-turn helpful/harmless dialogues.

**Candidate C — Alpaca / Dolly instruction data.** 15–52k instruction/response pairs, no preference data.

| Criterion | A: TL;DR | B: HH-RLHF | C: Alpaca/Dolly |
|---|---|---|---|
| Suitability for GPT-2 124M | **Strong** — dataset was built for GPT-2/3-class models; posts filtered to fit 1024-token context; summarization is learnable at 124M | Weak — open-ended dialogue helpfulness is far beyond 124M capacity | Weak — 124M cannot instruction-follow meaningfully |
| SFT compatibility | **Strong** — clean prompt→completion pairs with human references | Marginal — must extract chosen turns; multi-turn format strains context | Strong on format, weak on achievability |
| Reward-model compatibility | **Strong** — real human preferences, on-distribution with SFT | Nominal yes, but preferences (tone, safety, nuance) are invisible at 124M ⇒ RM learns noise | **None** — no preference data; would require synthetic pairs, reintroducing the mixed-data failure |
| DPO compatibility | **Strong** — same pairs, same distribution as SFT | Same weakness as RM | None |
| PPO compatibility | **Strong** — RM trained on-distribution; length bias is a *known, measurable* exploit we predict in advance | RM too noisy to be a meaningful reward | None |
| Debugging difficulty | **Low** — bad summaries are visible at a glance; failures attributable | High — cannot distinguish "code wrong" from "task impossible at this scale" | Medium, but the pipeline dead-ends after SFT |
| Evaluation quality | **Strong** — references exist, quality is human-judgeable, blind eval feasible | Poor — judging helpfulness of a 124M model is judging noise | Poor beyond SFT |
| Interview value | **Highest** — the founding RLHF paper's dataset; every observed phenomenon maps to known literature | Good brand recognition, bad science at this scale | Low |

### Decision

**Reddit TL;DR (`openai/summarize_from_feedback`) is the project's single spine.** It is the only public dataset satisfying all three pipeline requirements at GPT-2 scale — unsurprisingly, since it was created for exactly this pipeline at exactly this scale. HH-RLHF is rejected not because it is a bad dataset but because at 124M it produces unattributable failures — precisely the previous project's disease. Alpaca/Dolly is rejected because it dead-ends after SFT.

**Auxiliary instrument (not a second task):** IMDB + frozen sentiment classifier, used solely as the PPO correctness gate (Milestone 4.2). Justification for the exception: PPO against a *learned* RM confounds two failure sources (broken PPO vs. noisy reward). The testbed's objective reward isolates the first. It generates no evaluation claims and shares no data with the main task.

**Fixed subsampling (frozen now to prevent mid-project drift):** ~30k SFT examples, ~50k preference pairs (held-out split fixed once, reused by RM and DPO), 200 held-out evaluation prompts, the 20-prompt fixed qualitative suite. Sized to complete each training run within a single Colab session with checkpoint-resume as backstop.

---

## 5. Experiment Design

Every stage follows the same discipline: hypothesis stated before training, a correctness gate separate from a quality target, and a pre-written debugging order so that a bad result triggers a procedure, not a panic.

### 5.1 Supervised Fine-Tuning

- **Hypothesis:** GPT-2 124M fine-tuned on TL;DR pairs with completion-only loss will produce recognizable, on-format summaries, measurably better than base GPT-2 prompted with the same template.
- **Expected behaviour:** Held-out loss drops quickly for ~1 epoch then flattens; overfitting appears within 2–3 epochs at this model/data ratio. Outputs shift from generic Reddit continuation to summary-shaped text.
- **Success metrics:** Correctness gate — one-batch overfit reaches ~0 loss. Quality — held-out perplexity below base GPT-2's; ≥15/20 fixed prompts judged on-task; ROUGE-L within a plausible band (a sanity fence, not a target).
- **Failure modes:** Unmasked prompt loss (model parrots the post); pad/EOS mishandling (GPT-2 ships no pad token); right-side truncation deleting summaries; LR too high erasing pretrained knowledge (loss drops, samples turn to mush).
- **Debugging strategy, in order:** (1) one-batch overfit test; (2) decode a full training batch and inspect labels and masks *by eye*; (3) compare template against the paper's; (4) only then, hyperparameters. Data inspection before loss-curve theorizing, always.
- **Common implementation mistakes:** Forgetting label shift (or double-shifting when the model output already shifts); computing the mask over `input_ids` but applying it to shifted labels; averaging loss over all tokens instead of unmasked tokens (silently changes the effective LR per example length).
- **Engineering lesson:** Loss masking *is* the objective. Two models with identical loss curves can be learning different tasks.

### 5.2 Reward Modeling

- **Hypothesis:** An SFT-initialized GPT-2 with a scalar head trained with Bradley-Terry loss reaches held-out preference accuracy in the 62–70% band — near the inter-annotator ceiling — and exhibits measurable length bias.
- **Expected behaviour:** Accuracy rises fast, saturates well before one epoch's end, then held-out accuracy degrades (RMs overfit quickly). Reward margins on held-out data form a wide distribution with substantial overlap — human preferences are noisy.
- **Success metrics:** Correctness gate — 100% on the hand-built trivial set (real summary vs. gibberish); loss symmetric under chosen/rejected swap. Quality — held-out accuracy > 60%; length-bias correlation measured and reported.
- **Failure modes:** Reading reward at a padded position (plausible-looking but broken RM — the trivial set catches it); accuracy stuck at 50% (pairing bug: chosen/rejected columns misaligned); accuracy suspiciously high, > 75% (data leakage between splits, or the same post appearing in train and test).
- **Debugging strategy:** (1) trivial set; (2) decode the exact token position the scalar head reads; (3) verify swap symmetry; (4) audit the split for post-level leakage; (5) only then, training hyperparameters.
- **Common implementation mistakes:** `argmax` over attention mask to find the last token when padding is on the left vs. right (know your padding side and assert it); concatenating chosen/rejected into one batch but shuffling them out of correspondence; fine-tuning the head only and freezing the backbone (works poorly, worth one deliberate ablation).
- **Engineering lesson:** An RM's accuracy ceiling is set by annotator agreement, not by model capacity — chasing 90% means you're fitting noise. And every bias the RM has becomes an attack surface for PPO later; measuring bias now is buying insurance.

### 5.3 DPO

- **Hypothesis:** DPO from the SFT checkpoint increases the implicit-reward margin on held-out pairs and yields summaries the (blinded) author prefers over SFT, at some β in {0.05, 0.1, 0.5}; and — the literature-backed prediction — chosen-response logprobs will *fall* during training even as margins rise.
- **Expected behaviour:** Margins grow steadily; both chosen and rejected sequence logprobs drift downward with rejected falling faster; low β shows visible drift from the reference (longer, stranger outputs), high β barely moves.
- **Success metrics:** Correctness gate — the hand-computed-example unit test; zero gradient reaches the reference model. Quality — held-out implicit-reward accuracy above SFT's; blinded preference on the fixed suite favors DPO for at least one β; KL-from-reference monitored throughout.
- **Failure modes:** Off-by-one in logprob alignment (margins move but text quality is incoherent with the metric); averaged instead of summed logprobs (β silently means something else; sweep results become uninterpretable); reference model updating (KL stays near zero while the model degenerates — nothing anchors it); degenerate repetition at low β.
- **Debugging strategy:** (1) re-run the hand-example test; (2) assert reference `requires_grad` is False *and* its outputs are under `torch.no_grad`; (3) plot chosen/rejected logprobs separately — most DPO pathologies are legible in that pair of curves; (4) sample and read outputs at each checkpoint; (5) then β.
- **Common implementation mistakes:** Recomputing reference logprobs every epoch instead of caching (correctness-neutral but doubles compute — an engineering trade-off worth a lab note); masking prompt tokens in policy logprobs but not reference logprobs; dtype drift between policy and reference forward passes.
- **Engineering lesson:** DPO optimizes a *margin*, not a likelihood — the objective is satisfied by making rejected responses much worse, not chosen ones better. Reading the loss function tells you what the model is actually being asked to do.

### 5.4 PPO

- **Phase A hypothesis (testbed):** Our PPO implementation, run against a frozen sentiment classifier on IMDB continuations, increases mean reward across ≥2 seeds; with the KL penalty deliberately weakened, it visibly reward-hacks (positive-word spam, repetition).
- **Phase B hypothesis (TL;DR):** PPO against our Stage-2 RM improves RM scores over SFT within a KL budget, and inherits the RM's measured length bias as output-length drift — a cross-stage prediction made *before* the run.
- **Expected behaviour:** Testbed reward climbs within a few hundred updates. On TL;DR: reward rises, KL rises and must be held by the coefficient, entropy declines slowly. Length distribution shifts upward if the length-bias prediction holds.
- **Success metrics:** Correctness gates — step-0 ratio ≡ 1; GAE matches a hand-computed 3-step example; testbed gate passes before TL;DR begins. Quality — RM score above SFT on held-out prompts at bounded KL; entropy above collapse levels; win-rate and length analyses feeding Stage 5.
- **Failure modes:** Ratio ≠ 1 at step 0 (mismatched generation/training logprobs: padding side, temperature, dtype); KL explosion (coefficient too low, or a reward-scale bug making the KL term relatively negligible); value collapse (value loss diverges or explained variance goes negative — advantages become noise, policy updates become random); entropy collapse to deterministic repetition; reward hacking (the metric goes up while the text gets worse — the defining pathology of proxy optimization).
- **Debugging strategy, strictly in order:** (1) step-0 ratio check; (2) regression on the sentiment testbed — does the machinery still learn a clean reward?; (3) read the rollouts — actual text, not curves; (4) inspect KL, entropy, value-explained-variance curves; (5) *only then* touch hyperparameters. Tuning hyperparameters on a possibly-broken implementation is the cardinal sin this project is designed to avoid.
- **Common implementation mistakes:** Computing rollout logprobs under sampling but training-time logprobs under a different attention-mask convention; whitening advantages with batch size too small for stable statistics; applying the KL penalty at the sequence level when the derivation assumes per-token; forgetting to stop value-function gradients from flowing into the policy loss (or vice versa); off-policy drift from too many PPO epochs per rollout batch.
- **Engineering lesson:** PPO is not one algorithm but a stack of variance-reduction and trust-region patches, each existing because the simpler thing fails. Knowing *which* patch addresses *which* failure is the interview; the testbed is how you earn that knowledge safely.

### 5.5 Comparative Evaluation

- **Hypothesis:** PPO will lead by RM-judged win rate (it optimized that judge directly — inflated by construction), while blinded human evaluation will rank the methods differently; divergence between the two rankings is the expected headline finding.
- **Expected behaviour:** Non-trivial win rates for both DPO and PPO over SFT; PPO's RM margin larger than its human margin; length differences partially explaining win-rate differences.
- **Success metrics:** All models evaluated on identical prompts with identical sampling settings; blind protocol (shuffled pairs, hidden identity) completed before unblinding; results reported with the circularity caveat attached, not buried.
- **Failure modes:** Sampling-setting mismatch between models (invalidates every comparison — a single shared generation config is mandatory); evaluating on prompts seen in training; unblinding early and anchoring the human eval.
- **Debugging strategy:** If results look bizarre, verify the shared generation config first, then prompt-set hygiene, then re-examine per-example wins by reading actual pairs.
- **Common implementation mistakes:** Comparing models at different KL distances from SFT and attributing the difference to the algorithm; reporting win rate without length distributions alongside.
- **Engineering lesson:** Evaluating alignment methods with the same reward model that trained one of them is circular; recognizing and quantifying that circularity is worth more in an interview than any win-rate number.

---

## 6. Technical Risk Register

Ordered roughly by (likelihood × cost). Each risk maps to a test or gate defined in Sections 3 and 5.

**R1 — Prompt-mask errors in SFT (and reused everywhere).**
*How it happens:* the loss mask is computed over unshifted inputs but applied to shifted labels, or prompt lengths are recorded pre-tokenization. *Detection:* decoded-batch inspection shows loss applied to post tokens; model outputs parrot the post. *Debugging:* print `(token, label, mask)` triples for one example end-to-end. *Prevention:* `src/common/masking.py` is the single implementation, unit-tested with hand-built examples, imported by every stage.

**R2 — Logits/labels off-by-one.**
*How it happens:* logits at position *t* predict token *t+1*; forgetting the shift (or shifting twice) misaligns every logprob. *Detection:* `tests/test_logprobs.py` compares against manual computation; downstream symptom is DPO/PPO metrics that move while text quality contradicts them. *Debugging:* three-token toy sequence, compute the logprob of each token by hand. *Prevention:* one shared extraction function; nobody computes logprobs inline, ever.

**R3 — Padding bugs (GPT-2 has no pad token).**
*How it happens:* pad=EOS conventions differ across stages; padding side assumptions differ between generation (typically left) and training (typically right); last-token indexing breaks. *Detection:* RM trivial-set failure; ratio ≠ 1 at PPO step 0; loss depends on batch composition. *Debugging:* assert padding side explicitly; decode the exact positions being read. *Prevention:* padding convention documented in `common/masking.py` and asserted, not assumed, in every consumer.

**R4 — Reward read at the wrong token.**
*How it happens:* scalar head reads position −1, which is padding for shorter sequences. *Detection:* the trivial-pair set (gibberish vs. real) fails to hit 100%. *Debugging:* decode the token whose hidden state feeds the head. *Prevention:* last-non-pad indexing lives in one tested utility; trivial-set gate is mandatory before RM training counts as complete.

**R5 — Reference model receives gradients (DPO/PPO).**
*How it happens:* a forgotten `requires_grad_(False)`, or reference forward pass outside `torch.no_grad()`, or the reference sharing parameters with the policy via a shallow copy. *Detection:* gradient-flow unit test; symptom is a KL that stays eerily small while quality degrades — the anchor is drifting with the boat. *Debugging:* check `.grad` on reference parameters after a backward pass; verify the copy is deep. *Prevention:* a `freeze()` helper that flips flags *and* sets eval mode, plus the M3.1 gradient test.

**R6 — Sum vs. mean of token logprobs in DPO.**
*How it happens:* mean feels natural; the derivation requires sums. *Detection:* β sweep behaves nonsensically (β's effective value now depends on sequence length). *Prevention:* the hand-computed example in `tests/test_dpo_loss.py` uses unequal sequence lengths precisely so averaging fails the test.

**R7 — PPO ratio bugs.**
*How it happens:* rollout logprobs and training logprobs computed under different padding, masking, temperature, or dtype. *Detection:* `tests/test_ppo_ratio.py` — ratio must equal 1 at step 0 before any optimizer step. *Debugging:* diff the two logprob tensors token by token on one rollout. *Prevention:* the generation utility (M0.3) guarantees capture-vs-reforward consistency long before PPO exists.

**R8 — KL explosion in PPO.**
*How it happens:* KL coefficient too small relative to reward scale; or reward normalization changes mid-run; or the policy finds a high-reward degenerate mode. *Detection:* logged per-step KL curve with an explicit budget line. *Debugging:* read the rollouts — KL explosions almost always accompany visible text degeneration; then check reward scale, then the coefficient. *Prevention:* KL logged from the first run; testbed phase establishes a working coefficient regime before the real task.

**R9 — Value-function collapse.**
*How it happens:* value LR too high, value loss unclipped, or returns non-stationary early in training. *Detection:* value-loss curve and explained variance logged; explained variance ≤ 0 means the baseline is worse than useless. *Debugging:* check return magnitudes and whitening; inspect whether value predictions correlate with realized returns at all. *Prevention:* value-loss clipping implemented with the standard PPO recipe; explained variance on the default dashboard.

**R10 — Reward hacking.**
*How it happens:* inevitably — the policy optimizes the proxy, and every proxy has exploits (sentiment: positive-word spam; TL;DR: the RM's measured length bias). *Detection:* metric-vs-text divergence (reward up, quality down on read-through); length-distribution drift. *Debugging:* this isn't a bug to fix but a phenomenon to manage — tighten KL, examine which RM weakness is being exploited. *Prevention (of being fooled, not of the phenomenon):* fixed-prompt qualitative suite reviewed at every checkpoint; length tracked as a first-class metric. Deliberately induced on the testbed (M4.2) so it is recognized on sight later.

**R11 — Colab session loss / irreproducibility.**
*How it happens:* sessions die mid-run; a resumed run silently differs from an unbroken one. *Detection:* kill-and-resume test (M0.1) run before any real training. *Prevention:* checkpoints include optimizer + RNG state; all runs seeded; every experiment reproducible from its config dataclass.

**R12 — Evaluation invalidated by inconsistent generation settings.**
*How it happens:* models sampled at different temperatures/top-p/lengths during comparison. *Detection:* audit of the shared generation config; suspiciously large win rates. *Prevention:* one generation config object used for all comparative evaluation, by construction (`evaluation/compare.py` accepts models, not per-model settings).

---

## 7. Engineering Decisions

**D1 — GPT-2 124M as the base model.**
Chosen because PPO requires three resident models (policy+value, frozen reference, reward model) plus optimizer state, and 124M keeps all of them on a free Colab T4 without offloading tricks that obscure the algorithms; because the chosen dataset was built for this model class; and because failure is legible at this scale (a bad summary is visible; a bad 124M dialogue is indistinguishable from a good one). *Rejected:* Qwen/Llama 0.5–1.5B — better text, but PPO memory gets tight on a T4, and the TL;DR preference data is off-distribution for chat-tuned models; 7B-class — pure infrastructure project at this budget. *Trade-off accepted:* output quality is modest; the project's claims are about algorithms and training dynamics, not summary quality.

**D2 — Plain PyTorch; HF only for model weights and tokenizer.**
Every loss, training loop, rollout, and metric is hand-written, because the interview target is exactly the layer the libraries hide. HF supplies the pretrained transformer and BPE tokenizer because reimplementing attention teaches transformer internals, not post-training — a different project. *Rejected:* full from-scratch GPT-2 (considered seriously; ~2 weeks of pretraining-adjacent work displacing post-training depth); JAX (better for some RL work, wrong for a PyTorch-shop interview).

**D3 — No Trainer abstractions; no shared BaseTrainer.**
`Trainer`/`PPOTrainer`/`DPOTrainer` are rejected as the premise of the project. More deliberately, we also reject our *own* trainer abstraction: four training loops with some duplicated boilerplate, each readable top-to-bottom, beat an inheritance hierarchy where algorithmic differences hide in overridden methods. Duplication is a cost; illegibility is a bigger one at this repo's size. *Rejected:* PyTorch Lightning (same reasoning, more machinery).

**D4 — Reddit TL;DR as the single dataset spine.**
Full comparison in Section 4. The decisive property: it is the only public dataset providing SFT data, human preferences, and evaluable outputs at GPT-2 scale — because it was created for this exact pipeline (Stiennon et al. 2020). Every phenomenon we observe maps onto documented literature, which converts observations into interview discussions. *Rejected:* HH-RLHF (unattributable failures at 124M), Alpaca/Dolly (no preference data — dead-ends after SFT), synthetic preferences (reintroduces the mixed-data disease this design exists to cure).

**D5 — Order: SFT → RM → DPO → PPO.**
RM before DPO because DPO's derivation *is* Bradley-Terry plus a closed-form policy substitution — deriving BT first makes DPO a corollary instead of a formula. DPO before PPO because DPO exercises the logprob/masking/reference-model machinery in a stable, supervised setting, so by PPO time that machinery is tested and trusted; PPO then adds only rollouts, values, and the surrogate loss on top of known-good parts. *Rejected:* historical order (PPO before DPO) — pedagogically backwards: it debugs the hardest algorithm on untested plumbing. *Also rejected:* skipping PPO because "DPO won" — PPO is the deeper interview topic and half the field still runs on-policy RL.

**D6 — Evaluation strategy: RM win rates + blinded human eval + KL + length + diversity, with circularity stated.**
Multiple weak judges honestly combined beat one strong-looking judge with hidden bias. The RM is the scalable judge but is circular for PPO (Section 5.5); the blinded 50-sample self-evaluation is small but uncorrupted; KL-from-SFT and length distributions expose what the win rates conceal. *Rejected:* GPT-4-class LLM-as-judge (API cost, and it substitutes a different opaque judge rather than resolving circularity — noted in README as the standard industry mitigation); public benchmarks (meaningless at 124M); ROUGE as a headline metric (retained only as an SFT sanity fence).

**D7 — Scope: one model, one task, four algorithms, tests, lab notes — nothing else.**
Everything in the repo either implements an algorithm, verifies one, or documents what was learned. *Rejected, explicitly:* multi-GPU/FSDP, LoRA (unnecessary at 124M — would be resume-driven, violating the project's own rules; documented as the first change at scale), serving/deployment, Docker, config frameworks, web UI, additional datasets, GRPO (acknowledged as the natural extension; a stretch goal only if the core lands early — a shallow GRPO would dilute a deep PPO).

---

## 8. Final Deliverable

What an interviewer at a post-training company should conclude within ten minutes of opening the repository:

**"This person understands the pipeline, not the library."** Four algorithms in plain PyTorch, each with its derivation written in the author's own words *before* the implementation, each with math-verification tests (a hand-computed DPO example; a PPO step-0 ratio invariant; masking and logprob tests with fabricated sequences). Almost no learning-project repo has tests that verify mathematics; this one treats them as the definition of "done."

**"This person has seen the failure modes firsthand."** Lab notes containing real training curves of things going wrong — reward hacking induced and photographed on the testbed, KL behavior under a weakened penalty, the DPO chosen-logprob decline, the RM's length bias predicted in Stage 2 and confirmed or refuted in Stage 4. Post-training work is mostly diagnosing pathological runs; the notes prove the author has done that work, not just read about it.

**"This person exercises scientific judgment."** One dataset chosen for stated reasons over branded alternatives; hypotheses written before runs; a correctness gate separating "my code is right" from "my results are good"; an evaluation section that identifies its own circularity instead of quoting inflated win rates.

**"This person knows where the project sits."** A README that states limitations plainly — 124M outputs are modest, the human eval is n=1, the RM judge is circular for PPO — and a "what changes at 7B" section (LoRA/QLoRA, FSDP or DeepSpeed, vLLM for rollout generation, separated reward-model serving, LLM-as-judge evaluation, preference-data operations) demonstrating awareness of production scale without pretending to have built it.

And the success criterion behind all of it, restated from the project's founding conversation: **the author can explain any file, any function, any tensor shape, any curve, and any decision in this repository without preparation — because every one of them was written, derived, tested, broken, and fixed by hand.**

---

*End of specification. Frozen 2026-07-02. Implementation begins at Milestone 0.1.*


