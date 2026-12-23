"""
SARING PROMPT RLVR — buang soal yang TIDAK memberi gradien.

KENAPA (terukur 2026-07-13, 03_rlvr/probe_reward_dist.py)
---------------------------------------------------------
Model sudah HAFAL data training: benar 95,8% di ReSocratic, tapi cuma 52,25% di
benchmark. GRPO menghitung advantage RELATIF DI DALAM GRUP -- kalau semua rollout
satu prompt dapat reward SAMA, advantage = 0 -> gradien NOL, sambil tetap memakan
waktu generasi + eksekusi SCIP.

  temp 0,9 -> cuma 20% grup memberi gradien (80% GPU sia-sia)
  temp 1,2 -> 43,3%  (dipilih; lihat ablation di CHANGELOG)

Menyaring prompt = memakai 100% putaran generasi, bukan 43%.

CATATAN: `data.filter_pass_rate_threshold` + `filter_k_samples` sudah ada di config
SEJAK AWAL -- rancangan aslinya memang mengantisipasi ini -- tapi TIDAK PERNAH
DIIMPLEMENTASIKAN (grep: nol kemunculan di seluruh *.py). Skrip ini menuntaskannya.

RANCANGAN
---------
1. Generate k rollout/prompt dgn vLLM (4-bit + adapter statis, TANPA TRL -- jalur
   yang terbukti waras; sinkronisasi TRL merusak bobot, lihat vllm_lora_patch.py).
2. Skor tiap rollout dgn reward fn yang SAMA PERSIS dgn RLVR (build_reward_fn).
   Skoring DIPARALELKAN di sini saja (8 thread) -- graded.py sekuensial dan itu
   2 jam untuk 10rb rollout. graded.py TIDAK diubah (dipakai training).
3. SIMPAN SEMUA hasil mentah per prompt (level tiap rollout, reward, n_benar).
   Kriteria filter diterapkan BELAKANGAN, dari file -- jadi kalau kriterianya mau
   diubah, TIDAK PERLU generate ulang di GPU.

Resumable: chunk per 250 prompt, tulis JSONL tiap chunk.

Output:
  data/rlvr_prompt_stats.jsonl   -- SEMUA prompt yg discreening (data mentah)
  data/rlvr_prompts_filtered.json -- yang lolos (siap dipakai RLVR)

Pakai:
  .venv-rl/bin/python 01_training_data/filter_rlvr_prompts.py --n-prompts 2500 --k 4
"""
import argparse
import json
import os
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import yaml  # noqa: E402

from orlib.data.dataset import build_prompt, get_solution  # noqa: E402
from orlib.training.rlvr import build_reward_fn  # noqa: E402

STATS = "data/rlvr_prompt_stats.jsonl"
OUT = "data/rlvr_prompts_filtered.json"

# Level yang berarti "kode BENAR-BENAR jalan sampai solver" (bukan sekadar rusak).
EXECUTED = {"L3", "L4", "L5", "L6"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_instruct.yaml")
    ap.add_argument("--n-prompts", type=int, default=2500)
    ap.add_argument("--k", type=int, default=4, help="rollout per prompt saat screening")
    ap.add_argument("--chunk", type=int, default=250)
    ap.add_argument("--workers", type=int, default=8, help="thread skoring SCIP")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    rl = cfg["rlvr"]

    data = json.load(open(cfg["data"]["resocratic_path"]))
    n_train = int(len(data) * cfg["data"]["train_split"])
    train = data[:n_train]
    random.seed(args.seed)
    sample = random.sample(train, min(args.n_prompts, len(train)))

    done = set()
    if os.path.exists(STATS):
        with open(STATS) as f:
            for line in f:
                if line.strip():
                    done.add(json.loads(line)["q"])
        print(f"[filter] resume: {len(done)} prompt sudah discreening")

    todo = [it for it in sample if it["question"] not in done]
    print(f"[filter] {len(todo)} prompt x {args.k} rollout | temp={rl['temperature']} "
          f"| skoring {args.workers} thread", flush=True)
    if not todo:
        print("[filter] tak ada yang perlu digenerate.")

    if todo:
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest

        llm = LLM(model=cfg["model"]["name"], quantization="bitsandbytes",
                  dtype="bfloat16", gpu_memory_utilization=0.75,
                  max_model_len=rl["vllm_max_model_length"],
                  enable_lora=True, max_lora_rank=cfg["lora"]["r"],
                  enable_prefix_caching=False)
        sp = SamplingParams(temperature=rl["temperature"], n=args.k,
                            max_tokens=rl["max_completion_length"])
        lora_req = LoRARequest("sft", 1, rl["sft_checkpoint"])
        reward_fn = build_reward_fn(cfg)

        with open(STATS, "a") as fout:
            for c0 in range(0, len(todo), args.chunk):
                chunk = todo[c0:c0 + args.chunk]
                outs = llm.generate([build_prompt(it["question"]) for it in chunk],
                                    sp, lora_request=lora_req, use_tqdm=False)

                # Skoring PARALEL: SCIP jalan di subprocess -> thread cukup (I/O bound).
                def score(pair):
                    it, o = pair
                    texts = [x.text for x in o.outputs]
                    with ThreadPoolExecutor(max_workers=args.workers) as ex:
                        res = list(ex.map(
                            lambda t: reward_fn.sandbox.run(t, it["answer"],
                                                            get_solution(it)),
                            texts))
                    levels = [reward_fn.STATUS_TO_LEVEL.get(r.status, "L0") for r in res]
                    rewards = [reward_fn._reward_for_level(l) for l in levels]
                    return {
                        "q": it["question"],
                        "answer": it["answer"],
                        "levels": levels,
                        "rewards": rewards,
                        "uniq": len(set(rewards)),
                        "n_correct": sum(1 for l in levels if l in ("L5", "L6")),
                        "n_executed": sum(1 for l in levels if l in EXECUTED),
                    }

                for it, o in zip(chunk, outs):
                    rec = score((it, o))
                    fout.write(json.dumps(rec) + "\n")
                fout.flush()
                os.fsync(fout.fileno())
                print(f"[filter] {min(c0 + args.chunk, len(todo))}/{len(todo)}", flush=True)

    # ---- Terapkan kriteria DARI FILE (bisa diubah tanpa GPU) ----------------
    stats = [json.loads(l) for l in open(STATS) if l.strip()]
    by_q = {r["q"]: r for r in stats}

    keep, why = [], Counter()
    for it in data:
        r = by_q.get(it["question"])
        if r is None:
            continue
        # 1) WAJIB: reward bervariasi -> advantage != 0 -> ADA gradien.
        if r["uniq"] < 2:
            why["seragam (gradien nol)"] += 1
            continue
        # 2) WAJIB: minimal 1 rollout benar-benar sampai solver. Grup yang variasinya
        #    cuma "rusak vs rusak lain" (L0 vs L1) hanya mengajari model melawan derau
        #    temperature -- bukan mengajari Operations Research.
        if r["n_executed"] == 0:
            why["variasi cuma antar-kerusakan"] += 1
            continue
        rec = dict(it)
        rec["_screen"] = {"levels": r["levels"], "n_correct": r["n_correct"]}
        keep.append(rec)
        why["LOLOS"] += 1

    n = len(stats)
    print("\n" + "=" * 64)
    print(f"HASIL SARING ({n} prompt discreening, k={args.k}, temp={rl['temperature']})")
    print("=" * 64)
    for k_, v in why.most_common():
        print(f"  {k_:<34}{v:>6}  {100*v/max(n,1):>5.1f}%")
    json.dump(keep, open(OUT, "w"))
    print(f"\n-> {OUT}  ({len(keep)} prompt SIAP untuk RLVR)")
    print(f"-> {STATS}  (data mentah -- kriteria bisa diubah TANPA GPU)")


if __name__ == "__main__":
    main()
