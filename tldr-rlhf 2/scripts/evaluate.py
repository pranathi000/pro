"""Final head-to-head. Usage:
  python scripts/evaluate.py --sft runs/sft-v1/step_900.pt \
      --dpo runs/dpo-beta0.1/step_2000.pt --ppo runs/ppo-tldr/step_300.pt \
      --rm runs/rm-v1/step_2000.pt
PPO checkpoints hold PolicyWithValue state; --ppo loads the lm.* subtree.
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.base import BaseConfig
from src.common.logging_utils import set_seed
from src.evaluation.compare import compare
from src.ppo.train import build_reward
from src.data.tldr import TLDRSFTDataset


def load_lm(checkpoint: str, device: str, ppo: bool = False):
    from transformers import GPT2LMHeadModel
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    sd = payload["model"]
    if ppo:  # PolicyWithValue prefixes the LM under "lm."; drop the value head
        sd = {k[len("lm."):]: v for k, v in sd.items() if k.startswith("lm.")}
    model.load_state_dict(sd)
    return model.to(device).eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sft", required=True)
    p.add_argument("--dpo", required=True)
    p.add_argument("--ppo", required=True)
    p.add_argument("--rm", required=True)
    p.add_argument("--n-prompts", type=int, default=200)
    p.add_argument("--out-dir", default="runs/eval")
    a = p.parse_args()

    from transformers import GPT2TokenizerFast
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")

    sft = load_lm(a.sft, device)
    models = {"sft": sft, "dpo": load_lm(a.dpo, device),
              "ppo": load_lm(a.ppo, device, ppo=True)}

    # held-out prompts: validation split — no training stage ever saw them
    ds = TLDRSFTDataset(tokenizer, "valid", a.n_prompts)
    prompts = [ex.input_ids[: ex.prompt_len] for ex in ds.examples]
    prompt_texts = [tokenizer.decode(p) for p in prompts]

    class _Cfg:  # minimal shim for build_reward's RM branch
        task, model_name, reward_checkpoint = "tldr", "gpt2", a.rm
    reward_fn = build_reward(_Cfg, tokenizer, device)

    report = compare(models, sft, reward_fn, prompts, prompt_texts, tokenizer,
                     device, a.out_dir)
    import json
    print(json.dumps(report, indent=1))
    print("\nNow do the blind eval: fill your_choice in blind_eval.json, "
          "THEN open the key file. Not before.")
