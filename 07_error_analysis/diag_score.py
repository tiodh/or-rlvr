"""
DIAGNOSTIK: skor hasil vLLM di benchmark X (n pertama), lalu bandingkan dengan
baseline HF-nf4 yang SUDAH ADA di cache eval penuh (tak perlu re-run HF -- hemat).

Cache eval: results/.cache__checkpoints__sft__final__<bench>.jsonl  (punya kunci
"i" dan "status", checkpoint & max_new_tokens sama dengan bench_gen).

Pakai (WAJIB .venv, butuh pyscipopt):
  .venv/bin/python 07_error_analysis/diag_score.py --benchmark nl4opt --n 50
"""
import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml  # noqa: E402

from orlib.evaluation.benchmarks import load_benchmark  # noqa: E402
from orlib.reward.solver import SCIPSandbox  # noqa: E402

OK = ("correct", "correct_formula")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--benchmark", default="nl4opt")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--ckpt-name", default="checkpoints__sft__final")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    vl_path = f"results/bench/vllm_{args.benchmark}_n{args.n}.jsonl"
    if not os.path.exists(vl_path):
        sys.exit(f"BELUM ADA: {vl_path}")

    vl_rows = [json.loads(l) for l in open(vl_path) if "_meta" not in l]

    bm = next(b for b in cfg["evaluation"]["benchmarks"]
              if b["name"] == args.benchmark)
    samples = load_benchmark(args.benchmark, bm["path"])[:args.n]
    sandbox = SCIPSandbox(timeout=cfg["reward"]["timeout_seconds"])

    print(f"Menilai vLLM ({args.benchmark}, n={len(vl_rows)}) ...", flush=True)
    vl_status = []
    for r in vl_rows:
        s = samples[r["i"]]
        vl_status.append(sandbox.run(r["text"], ground_truth=s.ground_truth,
                                     reference_formula=s.reference_formula).status)

    # baseline HF-nf4 dari cache eval penuh (indeks 0..n-1)
    cache = f"results/.cache__{args.ckpt_name}__{args.benchmark}.jsonl"
    hf_status = None
    if os.path.exists(cache):
        by_i = {d["i"]: d["status"] for d in (json.loads(l) for l in open(cache))}
        if all(i in by_i for i in range(len(vl_rows))):
            hf_status = [by_i[i] for i in range(len(vl_rows))]

    n = len(vl_rows)
    vl_correct = sum(s in OK for s in vl_status)
    print("\n" + "=" * 64)
    print(f"DIAGNOSTIK {args.benchmark} (n={n})   -- checkpoint {args.ckpt_name}")
    print("=" * 64)
    print(f"vLLM (bf16)  pass@1: {vl_correct}/{n} = {vl_correct/n*100:.1f}%")
    print(f"vLLM status: {dict(Counter(vl_status).most_common())}")

    if hf_status is None:
        print("\n(cache HF-nf4 tak lengkap utk n ini -> tak bisa dibandingkan)")
        return

    hf_correct = sum(s in OK for s in hf_status)
    same_correct = sum(1 for a, b in zip(hf_status, vl_status) if (a in OK) == (b in OK))
    same_status = sum(1 for a, b in zip(hf_status, vl_status) if a == b)
    print(f"\nHF   (nf4)   pass@1: {hf_correct}/{n} = {hf_correct/n*100:.1f}%   [dari cache eval]")
    print(f"HF   status: {dict(Counter(hf_status).most_common())}")
    print(f"\nselisih pass@1     : {(vl_correct-hf_correct)/n*100:+.1f}pp")
    print(f"status solver sama : {same_status}/{n}  ({same_status/n*100:.0f}%)")
    print(f"putusan benar/salah: {same_correct}/{n}  ({same_correct/n*100:.0f}%)  <- INI yang penting")

    print("\n" + "=" * 64)
    print("TAFSIR")
    print("=" * 64)
    delta = (vl_correct - hf_correct) / n * 100
    if abs(delta) <= 5:
        print("SETARA: bf16 tidak merusak hasil. Anjloknya mamo_complex kemungkinan")
        print("besar artefak benchmark tersulit (akurasi dekat lantai, n kecil).")
    elif delta < -5:
        print("ANJLOK JUGA di benchmark sinyal-kuat -> BUKAN artefak.")
        print("Dugaan: adapter QLoRA (dilatih di atas base nf4) tidak transfer ke base bf16.")
        print("Langkah berikut: kontrol HF+bf16+LoRA (mengisolasi dtype dari mesin).")
    else:
        print("vLLM justru LEBIH BAIK -- konsisten dgn nf4 = lossy.")

    out = f"results/bench/diag_{args.benchmark}_n{n}.json"
    with open(out, "w") as f:
        json.dump({
            "benchmark": args.benchmark, "n": n, "checkpoint": args.ckpt_name,
            "pass1_vllm_bf16": vl_correct / n, "pass1_hf_nf4": hf_correct / n,
            "delta_pp": round(delta, 1),
            "same_correct_verdict": same_correct, "same_status": same_status,
            "vllm_status": dict(Counter(vl_status)), "hf_status": dict(Counter(hf_status)),
        }, f, indent=2)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
