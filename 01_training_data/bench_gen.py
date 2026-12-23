"""
Benchmark generasi: backend HF (bnb-nf4, batch=1) vs vLLM (bf16, continuous batching).

Menghasilkan JSONL berisi teks + waktu, TANPA menilai (penilaian butuh pyscipopt
yang hanya ada di .venv). Skoring & perbandingan dilakukan 06_frontier/bench_compare.py.

Pakai:
  .venv/bin/python       01_training_data/bench_gen.py --backend hf    --n 30
  .venv-vllm/bin/python  01_training_data/bench_gen.py --backend vllm  --n 30

Sampel yang dipakai = N sampel PERTAMA dari benchmark (deterministik, sama di
kedua backend) -> perbandingan apple-to-apple.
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
    ap.add_argument("--backend", choices=["hf", "vllm"], required=True)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--checkpoint", default="checkpoints/sft/final")
    ap.add_argument("--benchmark", default="mamo_complex")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    bm = next(b for b in cfg["evaluation"]["benchmarks"]
              if b["name"] == args.benchmark)
    samples = load_benchmark(args.benchmark, bm["path"])[:args.n]
    questions = [s.question for s in samples]

    out_path = args.out or f"results/bench/{args.backend}_{args.benchmark}_n{args.n}.jsonl"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    print(f"[{args.backend}] {len(questions)} sampel dari {args.benchmark}, "
          f"max_new_tokens={cfg['evaluation']['max_new_tokens']}")

    if args.backend == "vllm":
        from orlib.inference.vllm_engine import VLLMEngine
        t_load = time.time()
        engine = VLLMEngine(cfg, args.checkpoint)
        load_s = time.time() - t_load

        t0 = time.time()
        texts = engine.generate(questions)      # SEMUA sekaligus
        wall_s = time.time() - t0
        n_tok = [len(engine.tokenizer(t)["input_ids"]) for t in texts]

    else:  # hf -- persis seperti Evaluator: satu prompt per giliran
        import torch
        from orlib.evaluation.evaluator import Evaluator
        ev = Evaluator(cfg)
        t_load = time.time()
        model, tokenizer = ev._load_model(args.checkpoint)
        load_s = time.time() - t_load

        texts, n_tok = [], []
        t0 = time.time()
        for i, q in enumerate(questions):
            txt = ev._generate(model, tokenizer, q)
            texts.append(txt)
            n_tok.append(len(tokenizer(txt)["input_ids"]))
            print(f"  {i+1}/{len(questions)} ({n_tok[-1]} tok, "
                  f"{time.time()-t0:.0f}s kumulatif)", flush=True)
        wall_s = time.time() - t0
        del model
        torch.cuda.empty_cache()

    total_tok = sum(n_tok)
    meta = {
        "backend": args.backend,
        "benchmark": args.benchmark,
        "n": len(questions),
        "checkpoint": args.checkpoint,
        "load_seconds": round(load_s, 1),
        "wall_seconds": round(wall_s, 1),
        "total_output_tokens": total_tok,
        "tokens_per_second": round(total_tok / wall_s, 1) if wall_s else 0,
        "seconds_per_sample": round(wall_s / len(questions), 1),
        "max_new_tokens": cfg["evaluation"]["max_new_tokens"],
    }

    with open(out_path, "w") as f:
        f.write(json.dumps({"_meta": meta}) + "\n")
        for i, (t, nt) in enumerate(zip(texts, n_tok)):
            f.write(json.dumps({"i": i, "n_tok": nt, "text": t}) + "\n")

    print("\n" + json.dumps(meta, indent=2))
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
