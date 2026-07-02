# tldr-rlhf

The complete RLHF post-training pipeline — **SFT → Reward Modeling → DPO → PPO
→ comparative evaluation** — implemented in plain PyTorch on one coherent task
(Reddit TL;DR summarization, the dataset of Stiennon et al. 2020), at GPT-2
124M scale, sized for a free Colab T4.

Hugging Face supplies only the pretrained model, tokenizer, and dataset
loading. Every loss, training loop, rollout, and metric is hand-written:
no `Trainer`, `PPOTrainer`, `DPOTrainer`, or `RewardTrainer`.

**Why this exists:** to demonstrate engineering understanding of post-training,
not to be a framework. Every design decision is recorded in
[DESIGN.md](DESIGN.md) (frozen before implementation); every algorithm has a
derivation in [docs/derivations/](docs/derivations/) written before its code;
every known failure mode maps to a test or a logged metric.

## The pipeline

| Stage | Code | Verify with |
|---|---|---|
| 0. Infrastructure | `src/common/` | `pytest tests/test_checkpoint_resume.py tests/test_logprobs.py` |
| 1. SFT | `src/sft/` | `python scripts/train_sft.py --overfit-one-batch` |
| 2. Reward model | `src/reward/` | trivial-pair gate (printed at end of training) |
| 3. DPO | `src/dpo/` | `pytest tests/test_dpo_loss.py` (hand-computed example) |
| 4. PPO | `src/ppo/` | `pytest tests/test_ppo_ratio.py tests/test_gae.py`, then the IMDB gate |
| 5. Evaluation | `src/evaluation/` | `python scripts/evaluate.py ...` |

## Run order (Colab T4)

```bash
pip install -r requirements.txt && pytest tests/ -v

python scripts/train_sft.py --run-name sft-v1                      # ~2-3 h
python scripts/train_rm.py  --run-name rm-v1  --sft-checkpoint runs/sft-v1/step_XXXX.pt
python scripts/train_dpo.py --sft-checkpoint runs/sft-v1/step_XXXX.pt --beta 0.1
python scripts/train_ppo.py --task imdb                            # correctness gate
python scripts/train_ppo.py --task imdb --kl-coef 0.0 --run-name ppo-nokl  # watch it hack
python scripts/train_ppo.py --task tldr --sft-checkpoint ... --reward-checkpoint ...
python scripts/evaluate.py  --sft ... --dpo ... --ppo ... --rm ...
```

Checkpoints carry optimizer + RNG state: every run is kill-and-resume safe
(`--resume`), which Colab makes non-optional.

## Design decisions in one breath each

Full rationale with rejected alternatives: DESIGN.md §7.

- **GPT-2 124M** — PPO needs three resident models; 124M keeps them all on a
  free T4 with zero tricks obscuring the algorithms.
- **One dataset spine** — TL;DR supplies SFT data, human preferences, AND
  evaluable outputs at this scale; it's the only public dataset that does.
- **IMDB testbed for PPO** — a frozen sentiment classifier gives a clean
  objective reward: if PPO can't climb it, the bug is ours. Gate before TL;DR.
- **RM ↔ DPO share preference code**; DPO precomputes reference logprobs
  (frozen model ⇒ constants) — faster, less memory, and reference-gradient
  bugs become impossible by construction.
- **PPO ratio uses untempered re-forward logprobs**, asserts ratio ≡ 1 at
  step 0, carries a dense KL penalty in rewards and clipping in the loss —
  two mechanisms, two timescales.
- **Evaluation is honest by construction** — one sampling config object for
  all models, held-out prompts, blind human-eval file, and the circularity
  caveat (the RM judges the model that trained on it) printed into the report.

## What changes at 7B scale

LoRA/QLoRA instead of full fine-tuning; FSDP or DeepSpeed for sharding; vLLM
for rollout generation (generation dominates PPO wall-clock); the reward model
served separately from the trainer; LLM-as-judge evaluation alongside human
eval; preference-data pipelines with inter-annotator QA. None of it changes
the mathematics in `src/` — which is the point of this repo.

## Honest limitations

124M outputs are modest; the blind human eval is n=1 (the author); RM-judged
win rates are structurally kind to PPO; single seed per headline run (seeds
are one flag, Colab-hours are finite). Each is discussed where it bites.
