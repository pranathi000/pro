"""Head-to-head comparison: SFT vs DPO vs PPO (DESIGN.md M5.1).

FAIRNESS BY CONSTRUCTION, not by discipline:
  * every model receives THE SAME prompt list and THE SAME SamplingConfig
    instance — the API takes {name: model} and ONE config, so per-model
    settings cannot exist (risk R12);
  * held-out prompts (validation split — never trained on by any stage);
  * blind human-eval file: pairs shuffled, identities in a separate key file
    you must not open until your judgments are recorded.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch

from src.common.generation import SamplingConfig, generate
from src.evaluation.metrics import (distinct_n, length_stats, mean_kl_from_sft,
                                    pairwise_win_rate)


@torch.no_grad()
def generate_all(models: dict, prompts: list[list[int]], tokenizer,
                 sampling: SamplingConfig, device: str, batch_size: int = 16) -> dict:
    """{name: model} -> {name: {"texts", "token_lists", "gen_outputs"}}.
    Same seed re-set per model so sampling noise is matched, not compounded."""
    from tqdm.auto import tqdm

    results = {}
    for name, model in models.items():
        torch.manual_seed(0)          # identical sampling randomness per model
        texts, token_lists, outs = [], [], []
        for s in tqdm(range(0, len(prompts), batch_size),
                      desc=f"generating [{name}]", unit="batch"):
            out = generate(model, prompts[s:s + batch_size], tokenizer.eos_token_id,
                           sampling, device)
            outs.append(out)
            for i in range(out.sequences.shape[0]):
                resp = out.sequences[i][out.response_mask[i].bool()]
                token_lists.append(resp.tolist())
                texts.append(tokenizer.decode(resp, skip_special_tokens=True))
        results[name] = {"texts": texts, "token_lists": token_lists, "outs": outs}
    return results


def compare(models: dict, sft_model, reward_fn, prompts, prompt_texts, tokenizer,
            device: str, out_dir: str | Path, n_blind: int = 50) -> dict:
    sampling = SamplingConfig(max_new_tokens=48, temperature=0.7)  # ONE config
    gen = generate_all(models, prompts, tokenizer, sampling, device)

    report: dict = {}
    scores = {}
    for name, g in gen.items():
        full = [p + t for p, t in zip(prompt_texts, g["texts"])]
        scores[name] = reward_fn.score(full).cpu()               # [N] RM scores
        stats = {**length_stats(g["token_lists"]),
                 "distinct2": distinct_n(g["token_lists"], 2),
                 "rm_score_mean": float(scores[name].mean())}
        # KL from SFT: concatenate metric over generation batches
        kls = [mean_kl_from_sft(models[name], sft_model, o.sequences,
                                o.attention_mask, o.response_mask, device)
               for o in g["outs"]]
        stats["kl_from_sft"] = sum(kls) / len(kls)
        report[name] = stats

    for a in models:
        for b in models:
            if a < b:
                report[f"{a}_vs_{b}"] = pairwise_win_rate(scores[a], scores[b])
    report["_caveat"] = ("RM-judged win rates are structurally inflated for any "
                         "model trained against this RM (PPO). Read them next to "
                         "kl_from_sft, len_mean, and the blind human eval.")

    # ---- blind human-eval file (DESIGN.md M5.1) -----------------------------
    rng = random.Random(7)
    names = list(models)
    pairs, key = [], []
    for i in rng.sample(range(len(prompts)), min(n_blind, len(prompts))):
        a, b = rng.sample(names, 2)
        left_is_a = rng.random() < 0.5
        L, R = (a, b) if left_is_a else (b, a)
        pairs.append({"prompt": prompt_texts[i][-800:],
                      "left": gen[L]["texts"][i], "right": gen[R]["texts"][i],
                      "your_choice": ""})
        key.append({"left": L, "right": R})
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "blind_eval.json").write_text(json.dumps(pairs, indent=1))
    (out_dir / "blind_eval_KEY_DO_NOT_OPEN.json").write_text(json.dumps(key))
    (out_dir / "report.json").write_text(json.dumps(report, indent=1))
    return report
