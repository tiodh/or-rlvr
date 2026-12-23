"""
pass@k FASE-2 (SCORE) — CPU (.venv, punya pyscipopt).

Baca sampel dari results/passk/gen/*.jsonl, skor tiap sampel via SCIP
(reuse solve+extract_code), hitung pass@k unbiased.

pass@k unbiased estimator (Chen et al. 2021):
  pass@k = mean_soal [ 1 - C(n-c, k) / C(n, k) ]  (c = #benar dari n)

Output:
  results/passk/passk_summary.json
  results/passk/passk_per_problem.csv
Lapor terpisah: 847 penuh vs subset wrong_value-528.
"""
import csv
import glob
import json
import math
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.analyze_wrongvalue_causes import solve  # noqa: E402
from scripts.analyze_components import extract_code   # noqa: E402

GEN = "results/passk/gen"
REL = 1e-6
KS = [1, 5, 10, 50]
# status R0 (utk breakout subset wrong_value)
R0 = "results/checkpoints__rlvr_instruct_graded__final__vllm.json"


def r0_status():
    d = json.load(open(R0))
    return {f"{b}#{it['i']}": it["status"]
            for b, bb in d["benchmarks"].items() for it in bb["details"]}


def is_correct(text, gt):
    code = extract_code(text)
    if not code:
        return False
    res = solve(code)
    if not res or res.get("obj") is None:
        return False
    return abs(res["obj"] - gt) / max(abs(gt), 1.0) < REL


def score_problem(path):
    lines = [json.loads(l) for l in open(path) if l.strip()]
    meta = lines[0]["_meta"]
    gt = meta["gt"]
    n = 0
    c = 0
    for rec in lines[1:]:
        n += 1
        if gt is not None and is_correct(rec["text"], gt):
            c += 1
    return {"pid": meta["pid"], "bench": meta["bench"], "gt": gt, "n": n, "c": c}


def passk(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def main():
    files = sorted(glob.glob(f"{GEN}/*.jsonl"))
    print(f"{len(files)} soal tergenerate -> skoring (SCIP, paralel)...", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i, r in enumerate(ex.map(score_problem, files), 1):
            results.append(r)
            if i % 50 == 0:
                print(f"  {i}/{len(files)}", flush=True)

    st = r0_status()
    wv = [r for r in results if st.get(r["pid"]) == "wrong_value"]

    def agg(rs, label):
        n_prob = len(rs)
        solved = sum(1 for r in rs if r["c"] > 0)      # ada >=1 benar dari 50
        curve = {f"pass@{k}": round(100 * sum(passk(r["n"], r["c"], k) for r in rs) / max(n_prob, 1), 3)
                 for k in KS}
        return {"label": label, "n_problems": n_prob,
                "solved_at_least_once": solved,
                "solved_pct": round(100 * solved / max(n_prob, 1), 2),
                **curve}

    summary = {"all_847": agg(results, "847 always-wrong"),
               "wrong_value_528": agg(wv, "wrong_value subset")}

    os.makedirs("results/passk", exist_ok=True)
    json.dump(summary, open("results/passk/passk_summary.json", "w"), indent=1)
    with open("results/passk/passk_per_problem.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pid", "bench", "gt", "n", "c", "r0_status"])
        w.writeheader()
        for r in sorted(results, key=lambda x: -x["c"]):
            w.writerow({**{k: r[k] for k in ["pid", "bench", "gt", "n", "c"]},
                        "r0_status": st.get(r["pid"], "")})

    print("\n" + "=" * 60)
    for key in ["all_847", "wrong_value_528"]:
        s = summary[key]
        print(f"[{s['label']}] N={s['n_problems']}  "
              f"solved>=1: {s['solved_at_least_once']} ({s['solved_pct']}%)")
        print("   " + "  ".join(f"{k}={s[k]}%" for k in [f'pass@{x}' for x in KS]))
    print("=" * 60)
    print("-> results/passk/passk_summary.json + passk_per_problem.csv")


if __name__ == "__main__":
    main()
