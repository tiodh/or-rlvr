"""
Re-run PENUH 6 benchmark (N=2023) di vLLM — satu proses, model dimuat SEKALI.

Kenapa bukan memanggil bench_gen.py 6x: tiap panggilan memuat ulang bobot
(~32-60 dtk) + membangun CUDA graph. Sekali muat, 6 benchmark -> hemat ~5 menit
dan menjamin engine yang SAMA persis dipakai untuk keenamnya.

Hasil per benchmark ditulis segera setelah selesai (tahan-crash: kalau mati di
tengah, benchmark yang sudah kelar tidak hilang dan akan di-SKIP saat diulang).

Skoring TIDAK dilakukan di sini (pyscipopt cuma ada di .venv) -> 06_frontier/vllm_full_score.py

Pakai:
  .venv-vllm/bin/python 06_frontier/vllm_full_eval.py --config config.yaml \
      --checkpoint checkpoints/sft/final --tag coder
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml  # noqa: E402

from orlib.evaluation.benchmarks import load_benchmark  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--checkpoint", default="checkpoints/sft/final")
    ap.add_argument("--tag", default="coder", help="nama pendek utk file output")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    outdir = f"results/vllm/{args.tag}"
    os.makedirs(outdir, exist_ok=True)

    benchmarks = cfg["evaluation"]["benchmarks"]
    todo = [b for b in benchmarks
            if not os.path.exists(os.path.join(outdir, f"{b['name']}.jsonl"))]
    if not todo:
        print("Semua benchmark sudah ada. Tak ada yang dikerjakan.")
        return

    print(f"[vllm-full] tag={args.tag} ckpt={args.checkpoint}")
    print(f"[vllm-full] akan dikerjakan: {[b['name'] for b in todo]}")
    print(f"[vllm-full] di-SKIP (sudah ada): "
          f"{[b['name'] for b in benchmarks if b not in todo]}")

    from orlib.inference.vllm_engine import VLLMEngine
    t_load = time.time()
    engine = VLLMEngine(cfg, args.checkpoint)   # <- SEKALI saja
    load_s = time.time() - t_load
    print(f"[vllm-full] model dimuat dalam {load_s:.1f} dtk\n", flush=True)

    t_all = time.time()
    grand_tok = 0
    for bm in todo:
        name = bm["name"]
        samples = load_benchmark(name, bm["path"])
        questions = [s.question for s in samples]

        print(f"[vllm-full] >>> {name}: {len(questions)} sampel ...", flush=True)
        t0 = time.time()
        texts = engine.generate(questions)
        wall = time.time() - t0

        n_tok = [len(engine.tokenizer(t)["input_ids"]) for t in texts]
        total = sum(n_tok)
        grand_tok += total
        meta = {
            "backend": "vllm", "benchmark": name, "n": len(questions),
            "checkpoint": args.checkpoint, "tag": args.tag,
            "load_seconds": round(load_s, 1),
            "wall_seconds": round(wall, 1),
            "total_output_tokens": total,
            "tokens_per_second": round(total / wall, 1) if wall else 0,
            "seconds_per_sample": round(wall / len(questions), 2),
            "max_new_tokens": cfg["evaluation"]["max_new_tokens"],
            "n_truncated": sum(1 for t in n_tok
                               if t >= cfg["evaluation"]["max_new_tokens"] - 8),
        }
        path = os.path.join(outdir, f"{name}.jsonl")
        with open(path, "w") as f:
            f.write(json.dumps({"_meta": meta}) + "\n")
            for i, (t, nt) in enumerate(zip(texts, n_tok)):
                f.write(json.dumps({"i": i, "n_tok": nt, "text": t}) + "\n")
            f.flush()
            os.fsync(f.fileno())
        print(f"[vllm-full] <<< {name}: {wall:.0f} dtk, "
              f"{meta['tokens_per_second']:.0f} tok/dtk, "
              f"mentok={meta['n_truncated']} -> {path}\n", flush=True)

    wall_all = time.time() - t_all
    print(f"[vllm-full] SELESAI. total {wall_all/60:.1f} menit, "
          f"{grand_tok} token, {grand_tok/wall_all:.0f} tok/dtk rata-rata.")


if __name__ == "__main__":
    main()
