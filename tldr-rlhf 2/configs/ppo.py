"""PPO hyperparameters. PPO has more knobs than everything else combined —
each carries its reasoning, because "what does this knob do when wrong" is
the PPO interview."""

from dataclasses import dataclass

from .base import BaseConfig


@dataclass(frozen=True)
class PPOConfig(BaseConfig):
    model_name: str = "gpt2"
    task: str = "imdb"                # GATE ORDER: "imdb" must pass before "tldr"
    sft_checkpoint: str = ""          # required for tldr; optional for imdb
    reward_checkpoint: str = ""       # RM checkpoint (tldr only)

    iterations: int = 300             # rollout->update cycles
    rollout_batch_size: int = 64      # episodes per rollout; token count is what
                                      # matters for whitening stats (~64*30 tokens)
    minibatch_size: int = 8
    ppo_epochs: int = 4               # passes over each rollout; MORE = better
                                      # sample reuse but growing off-policy drift —
                                      # watch approx_kl, reduce if it spikes
    n_prompts: int = 8_192

    max_new_tokens: int = 48
    temperature: float = 0.7          # exploration only; ratio math is untempered

    lr: float = 1e-6                  # RL on LMs runs 10x colder than SFT: the
                                      # objective is nonstationary (reward shifts
                                      # as the policy moves) and instability
                                      # compounds through rollouts
    clip_range: float = 0.2           # the PPO paper default; meaningful because
                                      # advantages are whitened to unit scale
    vf_coef: float = 0.5
    gamma: float = 1.0                # no discounting within a response
    lam: float = 0.95                 # GAE bias/variance dial
    kl_coef: float = 0.05             # reference-KL penalty weight. THE safety
                                      # knob: too low => reward hacking + drift
                                      # (deliberately try 0.0 on imdb to SEE it);
                                      # too high => policy barely moves
    max_grad_norm: float = 1.0
    sample_every: int = 10            # print rollouts — rule 3 of debugging
