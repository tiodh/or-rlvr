"""
Bandingkan hasil bench_gen.py: HF (bnb-nf4) vs vLLM (bf16).

Menjawab 2 pertanyaan yang menentukan boleh-tidaknya migrasi:
  1. KECEPATAN  -- berapa kali lipat sebenarnya? (klaim harus dibuktikan)
  2. KESETARAAN -- apakah jawabannya masih setara? bf16 != nf4, jadi teks bisa
     berbeda. Yang wajib setara adalah PUTUSAN SOLVER-nya (correct/wrong/...),
     bukan teksnya harus sama huruf per huruf.

Pakai (WAJIB .venv, butuh pyscipopt):
  .venv/bin/python 06_frontier/bench_compare.py --benchmark mamo_complex --n 30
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


def load_run(path):
    meta, rows = None, []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if "_meta" in d:
                meta = d["_meta"]
            else:
                rows.append(d)
    return meta, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--benchmark", default="mamo_complex")
    ap.add_argument("--n", type=int, default=30)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    hf_path = f"results/bench/hf_{args.benchmark}_n{args.n}.jsonl"
    vl_path = f"results/bench/vllm_{args.benchmark}_n{args.n}.jsonl"
    for p in (hf_path, vl_path):
        if not os.path.exists(p):
            sys.exit(f"BELUM ADA: {p} -- jalankan bench_gen.py dulu untuk backend itu.")

    hf_meta, hf_rows = load_run(hf_path)
    vl_meta, vl_rows = load_run(vl_path)

    bm = next(b for b in cfg["evaluation"]["benchmarks"]
              if b["name"] == args.benchmark)
    samples = load_benchmark(args.benchmark, bm["path"])[:args.n]
    sandbox = SCIPSandbox(timeout=cfg["reward"]["timeout_seconds"])

    def score(rows):
        out = []
        for r in rows:
            s = samples[r["i"]]
            res = sandbox.run(r["text"], ground_truth=s.ground_truth,
                              reference_formula=s.reference_formula)
            out.append(res.status)
        return out

    print("Menilai HF ...", flush=True)
    hf_status = score(hf_rows)
    print("Menilai vLLM ...", flush=True)
    vl_status = score(vl_rows)

    ok = ("correct", "correct_formula")
    hf_correct = sum(s in ok for s in hf_status)
    vl_correct = sum(s in ok for s in vl_status)

    print("\n" + "=" * 66)
    print("1. KECEPATAN")
    print("=" * 66)
    print(f"{'':22}{'HF (nf4, batch=1)':>21}{'vLLM (bf16, batched)':>22}")
    rows = [
        ("wall (detik)", hf_meta["wall_seconds"], vl_meta["wall_seconds"]),
        ("detik / sampel", hf_meta["seconds_per_sample"], vl_meta["seconds_per_sample"]),
        ("token / detik", hf_meta["tokens_per_second"], vl_meta["tokens_per_second"]),
        ("total token out", hf_meta["total_output_tokens"], vl_meta["total_output_tokens"]),
        ("load model (dtk)", hf_meta["load_seconds"], vl_meta["load_seconds"]),
    ]
    for label, a, b in rows:
        print(f"{label:22}{a:>21}{b:>22}")
    speedup = (vl_meta["tokens_per_second"] / hf_meta["tokens_per_second"]
               if hf_meta["tokens_per_second"] else 0)
    print(f"\n>>> SPEEDUP throughput: {speedup:.1f}x")

    print("\n" + "=" * 66)
    print("2. KESETARAAN HASIL  (bf16 vs nf4 -> teks boleh beda, putusan harus setara)")
    print("=" * 66)
    exact = sum(1 for a, b in zip(hf_rows, vl_rows) if a["text"] == b["text"])
    same_status = sum(1 for a, b in zip(hf_status, vl_status) if a == b)
    same_correct = sum(1 for a, b in zip(hf_status, vl_status)
                       if (a in ok) == (b in ok))
    n = len(hf_rows)
    print(f"teks identik persis : {exact}/{n}  ({exact/n*100:.0f}%)  <- wajar rendah, beda presisi")
    print(f"status solver sama  : {same_status}/{n}  ({same_status/n*100:.0f}%)")
    print(f"putusan benar/salah : {same_correct}/{n}  ({same_correct/n*100:.0f}%)  <- INI yang penting")
    print(f"\npass@1  HF  : {hf_correct}/{n} = {hf_correct/n*100:.1f}%")
    print(f"pass@1  vLLM: {vl_correct}/{n} = {vl_correct/n*100:.1f}%   (selisih {(vl_correct-hf_correct)/n*100:+.1f}pp)")
    print(f"\nHF   status: {dict(Counter(hf_status).most_common())}")
    print(f"vLLM status: {dict(Counter(vl_status).most_common())}")

    print("\n" + "=" * 66)
    print("PUTUSAN")
    print("=" * 66)
    if speedup < 3:
        print("TOLAK migrasi: speedup < 3x, tak sepadan dengan risikonya.")
    elif same_correct / n < 0.80:
        print("HATI-HATI: putusan benar/salah beda >20% -> bf16 mengubah hasil terlalu banyak.")
        print("Kalau migrasi, SELURUH tabel (kedua backbone) WAJIB di-run ulang di vLLM.")
    else:
        print(f"LAYAK migrasi: {speedup:.1f}x lebih cepat, putusan setara "
              f"{same_correct/n*100:.0f}%.")
        print("Tetap: hasil vLLM & bnb-nf4 JANGAN dicampur dalam satu tabel.")

    os.makedirs("results/bench", exist_ok=True)
    out = f"results/bench/compare_{args.benchmark}_n{args.n}.json"
    with open(out, "w") as f:
        json.dump({
            "hf": hf_meta, "vllm": vl_meta, "speedup": round(speedup, 2),
            "exact_text_match": exact, "same_status": same_status,
            "same_correct_verdict": same_correct, "n": n,
            "pass1_hf": hf_correct / n, "pass1_vllm": vl_correct / n,
            "hf_status": dict(Counter(hf_status)), "vllm_status": dict(Counter(vl_status)),
        }, f, indent=2)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
