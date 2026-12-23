"""
Less-is-More filtering -- replikasi dari SIRL.
Buang sampel dengan pass rate > threshold (terlalu mudah).
"""
import json
import os
import torch
from tqdm import tqdm
from .dataset import build_prompt
from ..reward.graded import GradedRewardFunction
from ..utils.logger import get_logger

logger = get_logger("filter")


def compute_pass_rate(
    model, tokenizer, samples: list,
    reward_fn: GradedRewardFunction,
    k: int = 10,
    max_new_tokens: int = 2048,
    temperature: float = 0.9,
    device: str = "cuda",
) -> list:
    """Hitung pass rate tiap sampel (berapa dari k rollout yang correct)."""
    pass_rates = []
    for item in tqdm(samples, desc="Computing pass rates"):
        prompt = build_prompt(item["question"])
        gt = item.get("answer")

        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        correct_count = 0

        with torch.no_grad():
            for _ in range(k):
                output = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    pad_token_id=tokenizer.eos_token_id,
                )
                generated = tokenizer.decode(
                    output[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True
                )
                _, levels = reward_fn([generated], [gt])
                if levels[0] in ("L5", "L6"):
                    correct_count += 1

        pass_rates.append(correct_count / k)

    return pass_rates


def filter_dataset(
    samples: list,
    model, tokenizer,
    reward_fn: GradedRewardFunction,
    threshold: float = 0.80,
    k: int = 10,
    cache_path: str = "./data/pass_rates.json",
) -> list:
    """Return filtered samples (buang yang pass_rate > threshold)."""
    # cek cache
    if os.path.exists(cache_path):
        logger.info(f"Loading cached pass rates from {cache_path}")
        with open(cache_path) as f:
            pass_rates = json.load(f)
    else:
        pass_rates = compute_pass_rate(model, tokenizer, samples, reward_fn, k=k)
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(pass_rates, f)

    filtered = [s for s, r in zip(samples, pass_rates) if r <= threshold]
    logger.info(f"Filtered: {len(samples)} -> {len(filtered)} "
                f"(removed {len(samples)-len(filtered)} too-easy samples)")
    return filtered
