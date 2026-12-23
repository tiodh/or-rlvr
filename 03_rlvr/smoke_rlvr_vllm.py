"""
Smoke test RLVR + vLLM colocate: 2 langkah optimizer saja.

Yang dibuktikan (semuanya BISA gagal, dan lebih baik gagal dalam 5 menit
daripada setelah 9 jam):
  1. trainer GRPO + engine vLLM MUAT bersama di satu RTX 4090 24GB
     (kuncinya: TRL mendeteksi bnb Linear4bit -> vLLM dimuat 4-bit ~5,5GB,
      bukan bf16 15,2GB -- lihat vllm_generation.py:337-344),
  2. adapter SFT ter-merge & tersinkron ke vLLM tiap langkah (merge/unmerge LoRA
     di atas basis 4-bit),
  3. reward L0-L6 (SCIP) jalan DI DALAM loop training,
  4. reward TIDAK seragam -> advantage != 0 -> ada gradien.

Poin 4 yang paling penting: kalau semua rollout dapat reward sama (mis. semua
format_error), advantage GRPO = 0 dan training tidak belajar apa pun sambil
tetap membakar GPU. Itu kegagalan SENYAP -- tak ada error, loss terlihat wajar.

Pakai:  .venv-rl/bin/python 03_rlvr/smoke_rlvr_vllm.py --config config_instruct.yaml
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

DUMP = "logs/smoke_completions.jsonl"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml  # noqa: E402
import torch  # noqa: E402

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")  # mesin ini tak punya nvcc


def vram(tag: str):
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        used = (total - free) / 2**30
        print(f"  [VRAM] {tag:<34} {used:5.1f} / {total/2**30:.1f} GB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_instruct.yaml")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--gen", type=int, default=None,
                    help="override num_generations (grad_accum ikut disamakan; "
                         "TRL wajib generation_batch_size %% num_generations == 0)")
    ap.add_argument("--gpu-util", type=float, default=None,
                    help="override vllm_gpu_memory_utilization")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # Batasi ke smoke: 2 langkah, jangan menyimpan checkpoint, jangan menimpa apa pun.
    cfg["rlvr"]["num_steps"] = args.steps
    cfg["rlvr"]["save_steps"] = 10**9
    cfg["rlvr"]["output_dir"] = "./checkpoints/_smoke_rlvr"
    if args.gen:
        cfg["rlvr"]["num_generations"] = args.gen
        cfg["rlvr"]["gradient_accumulation_steps"] = args.gen  # jaga kelipatan
    if args.gpu_util:
        cfg["rlvr"]["vllm_gpu_memory_utilization"] = args.gpu_util
    print(f"  [cfg] num_generations={cfg['rlvr']['num_generations']} "
          f"grad_accum={cfg['rlvr']['gradient_accumulation_steps']} "
          f"max_completion={cfg['rlvr']['max_completion_length']} "
          f"gpu_util={cfg['rlvr']['vllm_gpu_memory_utilization']}", flush=True)

    from orlib.training import rlvr as R

    # Sadap reward function untuk melihat distribusi level L0-L6 yang SEBENARNYA.
    levels_seen = Counter()
    rewards_seen = []
    orig_wrapper = R.rlvr_reward_wrapper

    def spy_wrapper(reward_fn):
        inner = orig_wrapper(reward_fn)

        def spied(prompts, completions, ground_truth=None,
                  reference_formula=None, **kw):
            t0 = time.time()
            rewards = inner(prompts, completions, ground_truth=ground_truth,
                            reference_formula=reference_formula, **kw)
            _, levels = reward_fn(completions, ground_truth, reference_formula)
            levels_seen.update(levels)
            rewards_seen.extend(rewards)
            n_trunc = sum(1 for c in completions if "```" not in c)
            # DUMP MENTAH: satu-satunya cara tahu KENAPA rollout dapat L0.
            # Tanpa ini kita cuma menebak-nebak ("format salah?" "kepotong?").
            with open(DUMP, "a") as f:
                for k, c in enumerate(completions):
                    f.write(json.dumps({
                        "level": levels[k] if k < len(levels) else None,
                        "reward": rewards[k] if k < len(rewards) else None,
                        "n_char": len(c),
                        "has_fence": "```" in c,
                        "has_code_tag": "[CODE]" in c,
                        "gt": ground_truth[k] if ground_truth and k < len(ground_truth) else None,
                        "head": c[:400],
                        "tail": c[-400:],
                    }) + "\n")
            print(f"  [reward] {len(completions)} rollout dlm {time.time()-t0:.1f}s | "
                  f"level={dict(levels_seen)} | tanpa-fence={n_trunc}", flush=True)
            return rewards

        spied.__name__ = "graded_reward"
        return spied

    R.rlvr_reward_wrapper = spy_wrapper

    os.makedirs("logs", exist_ok=True)
    open(DUMP, "w").close()   # mulai bersih tiap smoke
    vram("sebelum apa-apa")
    t0 = time.time()
    R.run_rlvr(cfg, sft_checkpoint=cfg["rlvr"]["sft_checkpoint"])
    wall = time.time() - t0
    vram("setelah training")

    print("\n" + "=" * 66)
    print(f"SMOKE SELESAI: {args.steps} langkah dalam {wall/60:.1f} menit")
    print(f"  distribusi level reward : {dict(levels_seen)}")
    if rewards_seen:
        uniq = len(set(rewards_seen))
        lo, hi = min(rewards_seen), max(rewards_seen)
        print(f"  reward: {len(rewards_seen)} rollout, {uniq} nilai unik, "
              f"rentang [{lo:.2f}, {hi:.2f}]")
        if uniq == 1:
            print("  !! GAGAL SENYAP: semua reward SAMA -> advantage=0 -> gradien NOL.")
            print("     Training akan 'jalan' tanpa belajar. Periksa reward/truncation.")
            sys.exit(1)
        print("  OK: reward bervariasi -> advantage != 0 -> ada sinyal belajar.")
    else:
        print("  !! tak ada reward tercatat -- reward fn tak pernah dipanggil?")
        sys.exit(1)
    print("=" * 66)


if __name__ == "__main__":
    main()
