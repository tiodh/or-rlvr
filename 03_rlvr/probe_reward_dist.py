"""
UKUR DISTRIBUSI REWARD: apakah GRPO punya SINYAL BELAJAR sama sekali?

KENAPA PERLU
------------
GRPO menghitung advantage RELATIF DI DALAM SATU GRUP (num_generations rollout
untuk prompt yang sama). Kalau seluruh rollout dalam grup itu dapat reward SAMA,
maka advantage = 0 -> gradien NOL -> prompt itu TIDAK MENGAJARKAN APA PUN,
sambil tetap memakan waktu generasi + eksekusi SCIP.

Grup seragam muncul dari DUA arah, dan keduanya sama-sama nol:
  - semua rollout BENAR   -> soal terlalu mudah bagi model
  - semua rollout SALAH   -> soal terlalu sulit bagi model
Yang berguna hanya grup CAMPUR.

Smoke 2026-07-13 (1 soal x 4 rollout) -> semuanya L6 (benar). Itu belum bisa
disimpulkan. Skrip ini mengukurnya di banyak soal.

Ini MASALAH NYATA di sini: prompt RLVR diambil dari ReSocratic -- data yang
PERSIS dipakai SFT. Model sudah dilatih meniru jawaban soal-soal itu, jadi wajar
kalau ia hampir selalu benar.

CATATAN: `data.filter_pass_rate_threshold` / `filter_k_samples` ada di config tapi
TIDAK DIPAKAI di kode mana pun (diverifikasi 2026-07-13). Jadi saat ini TIDAK ADA
penyaringan prompt sama sekali. Skrip ini juga menghasilkan bahan untuk filter itu.

CARA
----
vLLM statis (4-bit + adapter LoRA, TANPA TRL) -- jalur yang sudah terbukti waras.
Rollout persis seperti setelan RLVR: temperature & max_completion dari config.

Output: logs/reward_dist.json + ringkasan.
Pakai:  .venv-rl/bin/python 03_rlvr/probe_reward_dist.py --n-prompts 30 --k 8
"""
import argparse
import json
import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import yaml  # noqa: E402

from orlib.data.dataset import build_prompt, get_solution  # noqa: E402
# Pakai builder yang SAMA dgn RLVR sungguhan -> penilaian dijamin identik,
# bukan tiruan yang bisa diam-diam beda.
from orlib.training.rlvr import build_reward_fn  # noqa: E402

OUT = "logs/reward_dist.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_instruct.yaml")
    ap.add_argument("--n-prompts", type=int, default=30)
    ap.add_argument("--k", type=int, default=8, help="rollout per prompt (= num_generations)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temp", type=float, default=None,
                    help="override rlvr.temperature (uji apakah eksplorasi lebih "
                         "tinggi memecah grup seragam)")
    ap.add_argument("--tag", default="", help="akhiran nama file output")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    rl = cfg["rlvr"]
    if args.temp is not None:
        rl["temperature"] = args.temp
    lora = rl["sft_checkpoint"]

    data = json.load(open(cfg["data"]["resocratic_path"]))
    # Ambil dari SPLIT TRAIN (yang benar-benar dipakai RLVR), bukan sembarang.
    n_train = int(len(data) * cfg["data"]["train_split"])
    train = data[:n_train]
    random.seed(args.seed)
    sample = random.sample(train, args.n_prompts)

    print(f"[probe] {args.n_prompts} soal x {args.k} rollout | temp={rl['temperature']} "
          f"| max_tok={rl['max_completion_length']}", flush=True)

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(model=cfg["model"]["name"], quantization="bitsandbytes",
              dtype="bfloat16", gpu_memory_utilization=0.75,
              max_model_len=rl["vllm_max_model_length"],
              enable_lora=True, max_lora_rank=cfg["lora"]["r"],
              enable_prefix_caching=False)

    sp = SamplingParams(temperature=rl["temperature"], n=args.k,
                        max_tokens=rl["max_completion_length"])
    prompts = [build_prompt(it["question"]) for it in sample]
    outs = llm.generate(prompts, sp, lora_request=LoRARequest("sft", 1, lora))

    reward_fn = build_reward_fn(cfg)

    groups, lv_all = [], Counter()
    for it, o in zip(sample, outs):
        texts = [c.text for c in o.outputs]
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
        print(f"  uniq={uniq} mean={groups[-1]['mean']:.2f} "
              f"benar={groups[-1]['n_correct']}/{args.k} {dict(Counter(levels))}",
              flush=True)

    n = len(groups)
    seragam = [g for g in groups if g["uniq"] == 1]
    s_benar = [g for g in seragam if g["n_correct"] == args.k]
    s_salah = [g for g in seragam if g["n_correct"] == 0]
    campur = [g for g in groups if g["uniq"] > 1]

    print("\n" + "=" * 66)
    print("DISTRIBUSI REWARD — apakah GRPO punya sinyal belajar?")
    print("=" * 66)
    print(f"  grup CAMPUR  (ADA gradien)   : {len(campur):>3}/{n}  {100*len(campur)/n:>5.1f}%")
    print(f"  grup seragam (gradien NOL)   : {len(seragam):>3}/{n}  {100*len(seragam)/n:>5.1f}%")
    print(f"     - semua BENAR (kemudahan) : {len(s_benar):>3}/{n}  {100*len(s_benar)/n:>5.1f}%")
    print(f"     - semua SALAH (kesulitan) : {len(s_salah):>3}/{n}  {100*len(s_salah)/n:>5.1f}%")
    other = len(seragam) - len(s_benar) - len(s_salah)
    if other:
        print(f"     - seragam di level lain  : {other:>3}/{n}")
    print(f"\n  distribusi level (semua {n*args.k} rollout): {dict(lv_all.most_common())}")
    print(f"\n  TAFSIR: {100*len(campur)/n:.0f}% putaran generasi menghasilkan gradien.")
    print(f"          {100*len(seragam)/n:.0f}% GPU terbakar sia-sia tanpa filter prompt.")

    out = OUT.replace(".json", f"{args.tag}.json")
    json.dump({"temperature": rl["temperature"], "groups": groups,
               "levels": dict(lv_all),
               "n_campur": len(campur), "n_seragam": len(seragam),
               "n_seragam_benar": len(s_benar), "n_seragam_salah": len(s_salah)},
              open(out, "w"), indent=2)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
