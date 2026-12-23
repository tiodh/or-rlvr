"""
Gating #1 — base rollout composition, HF-transformers backend (untuk pgx1 GB10 /
ARM+Blackwell, di mana vLLM tak tersedia). SETARA dengan
scripts/probe_reward_dist_base.py: sampling, prompt, dan reward IDENTIK; hanya
mesin generasi = transformers .generate() (bukan vLLM).

Base Qwen2.5-7B-Instruct bf16 (tanpa adapter, tanpa quant), k rollout/prompt,
temperature dari --temp. Skor via GradedRewardFunction (L0..L6) yang SAMA dgn RLVR.

Output: logs/reward_dist<tag>.json  (schema identik dgn probe vLLM).
Pakai: .venv-rl/bin/python scripts/probe_reward_dist_base_hf.py --temp 0.7 --tag _base_t07
"""
import argparse
import json
import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from or_rlvr.data.dataset import build_prompt, get_solution  # noqa: E402
from or_rlvr.reward.graded import GradedRewardFunction, RewardConfig  # noqa: E402

OUT = "logs/reward_dist.json"


def build_reward_fn(cfg):
    # IDENTIK dgn or_rlvr.training.rlvr.build_reward_fn (tanpa import trl)
    return GradedRewardFunction(config=RewardConfig(**cfg["reward"]["levels"]),
                                timeout=cfg["reward"]["timeout_seconds"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_instruct.yaml")
    ap.add_argument("--n-prompts", type=int, default=30)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temp", type=float, default=None)
    ap.add_argument("--tag", default="_base")
    ap.add_argument("--max-new-tokens", type=int, default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    rl = cfg["rlvr"]
    temp = args.temp if args.temp is not None else rl["temperature"]
    max_new = args.max_new_tokens or rl["max_completion_length"]

    # sampling IDENTIK dgn probe vLLM: split train, seed, random.sample
    data = json.load(open(cfg["data"]["resocratic_path"]))
    n_train = int(len(data) * cfg["data"]["train_split"])
    train = data[:n_train]
    random.seed(args.seed)
    sample = random.sample(train, args.n_prompts)

    model_name = cfg["model"]["name"]
    print(f"[probe-hf] {args.n_prompts} soal x {args.k} rollout | temp={temp} | "
          f"max_new={max_new} | model={model_name}", flush=True)

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    reward_fn = build_reward_fn(cfg)

    groups, lv_all = [], Counter()
    for i, it in enumerate(sample):
        prompt = build_prompt(it["question"])
        inputs = tok(prompt, return_tensors="pt",
                     add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs, do_sample=True, temperature=temp,
                top_p=1.0, top_k=0, num_return_sequences=args.k,
                max_new_tokens=max_new, pad_token_id=tok.eos_token_id)
        gen = out[:, inputs["input_ids"].shape[1]:]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        gts = [it["answer"]] * len(texts)
        refs = [get_solution(it)] * len(texts)
        rewards, levels = reward_fn(texts, gts, refs)
        lv_all.update(levels)
        uniq = len(set(rewards))
        groups.append({
            "question": it["question"][:90],
            "answer": it["answer"],
            "rewards": rewards,
            "levels": levels,
            "uniq": uniq,
            "mean": sum(rewards) / len(rewards),
            "n_correct": sum(1 for l in levels if l in ("L5", "L6")),
        })
        print(f"  [{i+1}/{args.n_prompts}] uniq={uniq} "
              f"mean={groups[-1]['mean']:.2f} benar={groups[-1]['n_correct']}/{args.k} "
              f"{dict(Counter(levels))}", flush=True)

    out_path = OUT.replace(".json", f"{args.tag}.json")
    json.dump({"temperature": temp, "backend": "transformers",
               "groups": groups, "level_dist": dict(lv_all)},
              open(out_path, "w"), indent=2)
    n = len(groups)
    mixed = sum(1 for g in groups if 0 < g["n_correct"] < args.k)
    allc = sum(1 for g in groups if g["n_correct"] == args.k)
    allw = sum(1 for g in groups if g["n_correct"] == 0)
    corr = sum(g["n_correct"] for g in groups)
    print(f"\n=== SUMMARY temp={temp} ===")
    print(f"groups={n} mixed={mixed} all_correct={allc} all_wrong={allw}")
    print(f"correct={corr}/{n*args.k} ({corr/(n*args.k)*100:.1f}%)")
    print(f"levels={dict(lv_all)}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
