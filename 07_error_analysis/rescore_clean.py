#!/usr/bin/env python
"""Re-score 6-benchmark FA on the CLEAN subset (problems NOT in the 422 OTPO training pairs).
Contamination: otpo_pairs.jsonl pid = "{benchmark}#{index}" are drawn from the eval benchmarks.
Split each benchmark into trained (contaminated) vs clean, recompute micro for SFT / OTPO-orig /
gpt-4o with the identical FA scorer -> apple-to-apple, contamination-free ceiling comparison.
Run: .venv-rl/bin/python scripts/rescore_clean.py
"""
import os, sys, json, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from orlib.reward.solver import SCIPSandbox
from orlib.evaluation.benchmarks import _extract_ground_truth
import yaml

sb = SCIPSandbox(timeout=10)
benches = yaml.safe_load(open("config_eval_graded.yaml"))["evaluation"]["benchmarks"]

# trained (contaminated) indices per benchmark, from the OTPO pair provenance
trained = collections.defaultdict(set)
for l in open("data/otpo_pairs.jsonl"):
    pid = json.loads(l)["pid"]
    b, ix = pid.split("#"); trained[b].add(int(ix))
print("[contam] trained pairs per benchmark:", {k: len(v) for k, v in trained.items()},
      "total", sum(len(v) for v in trained.values()), flush=True)

TAGS = {"SFT": "sft_instruct_8k", "OTPO-orig": "otpo_ot_wnll0_bench", "gpt-4o": "gpt4o_bench"}


def score_one(text, gt):
    code = sb.extract_code_block(text)
    res = sb._execute_with_timeout(code) if code else None
    ov = res.get("objval") if res else None
    if ov is None or gt is None:
        return False
    return abs(ov - gt) / max(abs(gt), 1.0) < 1e-6


results = {}
for label, tag in TAGS.items():
    per_bench = {}
    cl_c = cl_n = ct_c = ct_n = 0
    for b in benches:
        name, path = b["name"], b["path"]
        items = json.load(open(path))
        gp = f"results/vllm/{tag}/{name}.jsonl"
        if not os.path.exists(gp):
            continue
        rows = [json.loads(l) for l in open(gp) if l.strip() and "_meta" not in l]
        bc_c = bc_n = 0  # clean per benchmark
        for r in rows:
            i = r["i"]
            if i >= len(items):
                continue
            idx = items[i].get("index")
            gt = None
            try:
                gt = _extract_ground_truth(items[i])
            except Exception:
                pass
            ok = score_one(r.get("text", ""), gt)
            contaminated = idx in trained[name]
            if contaminated:
                ct_n += 1; ct_c += ok
            else:
                cl_n += 1; cl_c += ok
                bc_n += 1; bc_c += ok
        per_bench[name] = (bc_c, bc_n, round(100 * bc_c / bc_n, 2) if bc_n else 0)
    results[label] = {
        "clean_micro": round(100 * cl_c / cl_n, 2) if cl_n else 0, "clean_correct": cl_c, "clean_n": cl_n,
        "contam_micro": round(100 * ct_c / ct_n, 2) if ct_n else 0, "contam_correct": ct_c, "contam_n": ct_n,
        "per_bench_clean": per_bench,
    }
    print(f"DONE {label}: clean {results[label]['clean_micro']}% ({cl_c}/{cl_n}) | "
          f"contaminated {results[label]['contam_micro']}% ({ct_c}/{ct_n})", flush=True)

json.dump(results, open("results/frontier_clean_rescore.json", "w"), indent=2)
print("\n===== CLEAN micro (1601 non-trained) =====", flush=True)
for label in TAGS:
    print(f"  {label:10} {results[label]['clean_micro']:6.2f}%  ({results[label]['clean_correct']}/{results[label]['clean_n']})", flush=True)
print("RESCORE-CLEAN-DONE", flush=True)
