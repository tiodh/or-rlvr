"""
Skor hasil vllm_full_eval.py dengan SCIP, lalu bandingkan dengan tabel HF-nf4
yang sudah ada (results/checkpoints__*__final.json).

WAJIB .venv (butuh pyscipopt).

Pakai:
  .venv/bin/python 06_frontier/vllm_full_score.py --tag coder \
      --hf-result results/checkpoints__sft__final.json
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
    ap.add_argument("--tag", default="coder")
    ap.add_argument("--hf-result", default="results/checkpoints__sft__final.json")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    outdir = f"results/vllm/{args.tag}"
    sandbox = SCIPSandbox(timeout=cfg["reward"]["timeout_seconds"])
    hf = json.load(open(args.hf_result))["benchmarks"] if os.path.exists(args.hf_result) else {}

    out = {}
    for bm in cfg["evaluation"]["benchmarks"]:
        name = bm["name"]
        path = os.path.join(outdir, f"{name}.jsonl")
        if not os.path.exists(path):
            print(f"LEWATI {name}: {path} belum ada")
            continue

        rows, meta = [], None
        for line in open(path):
            d = json.loads(line)
            (rows.append(d) if "_meta" not in d else None)
            if "_meta" in d:
                meta = d["_meta"]

        samples = load_benchmark(name, bm["path"])
        print(f"Menilai {name} ({len(rows)} sampel) ...", flush=True)
        status = []
        for r in rows:
            s = samples[r["i"]]
            status.append(sandbox.run(r["text"], ground_truth=s.ground_truth,
                                      reference_formula=s.reference_formula).status)
        n = len(rows)
        n_correct = sum(s in OK for s in status)
        out[name] = {
            "pass_at_1": n_correct / n, "n_samples": n, "n_correct": n_correct,
            "status": dict(Counter(status).most_common()),
            "n_truncated": meta.get("n_truncated") if meta else None,
            "wall_seconds": meta.get("wall_seconds") if meta else None,
            "tokens_per_second": meta.get("tokens_per_second") if meta else None,
        }

    print("\n" + "=" * 74)
    print(f"TABEL PENUH vLLM (bf16) vs HF (bnb-nf4)   -- tag={args.tag}")
    print("=" * 74)
    print(f"{'benchmark':<15}{'N':>5}{'HF nf4':>10}{'vLLM bf16':>12}{'delta':>10}{'mentok':>9}")
    tn = tc_hf = tc_vl = 0
    for name, r in out.items():
        n = r["n_samples"]; tn += n; tc_vl += r["n_correct"]
        p_vl = r["pass_at_1"] * 100
        if name in hf:
            p_hf = hf[name]["pass_at_1"] * 100; tc_hf += hf[name]["n_correct"]
            print(f"{name:<15}{n:>5}{p_hf:>9.2f}%{p_vl:>11.2f}%{p_vl-p_hf:>+9.2f}pp{r['n_truncated'] or 0:>9}")
        else:
            print(f"{name:<15}{n:>5}{'-':>10}{p_vl:>11.2f}%{'-':>10}{r['n_truncated'] or 0:>9}")
    if tn and tc_hf:
        print("-" * 74)
        print(f"{'MICRO-AVG':<15}{tn:>5}{tc_hf/tn*100:>9.2f}%{tc_vl/tn*100:>11.2f}%"
              f"{(tc_vl-tc_hf)/tn*100:>+9.2f}pp")
        print(f"benar: HF {tc_hf}/{tn} | vLLM {tc_vl}/{tn}")

    res = {"tag": args.tag, "benchmarks": out,
           "micro_pass_at_1_vllm": tc_vl / tn if tn else 0,
           "micro_pass_at_1_hf": tc_hf / tn if tn else 0,
           "n_total": tn}
    dst = f"results/vllm/{args.tag}_summary.json"
    with open(dst, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n-> {dst}")


if __name__ == "__main__":
    main()
