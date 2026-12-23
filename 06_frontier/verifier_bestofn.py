"""
①-A Verifier-guided best-of-N (REUSE 50 sampel pass@k pd 847 always-wrong).

Tanpa oracle: untuk tiap soal, dari 50 sampel (temp 0,8, RLVR R0):
  - re-solve tiap sampel (SCIP) -> (status, obj)
  - buang yang tak runnable/optimal
  - SELF-CONSISTENCY: pilih nilai objektif MAYORITAS (mode, toleransi rel 1e-6)
  - "solved" bila nilai terpilih == ground truth
Bandingkan: greedy(=0 by construction) vs single-sample@0.8 vs majority-vote vs oracle pass@50.

Output: results/passk/verifier_bestofn.json + per_problem CSV
"""
import csv
import glob
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.analyze_wrongvalue_causes import solve
from scripts.analyze_components import extract_code

GEN = "results/passk/gen"
REL = 1e-6
R0 = "results/checkpoints__rlvr_instruct_graded__final__vllm.json"


def close(a, b):
    return abs(a - b) / max(abs(b), 1.0) < REL


def process(path):
    lines = [json.loads(l) for l in open(path) if l.strip()]
    meta = lines[0]["_meta"]; gt = meta["gt"]
    objs = []          # nilai objektif sampel yang runnable/optimal
    first_correct = None
    for k, rec in enumerate(lines[1:]):
        code = extract_code(rec["text"])
        res = solve(code) if code else None
        ok = res and res.get("obj") is not None
        obj = res["obj"] if ok else None
        if ok:
            objs.append(obj)
        if first_correct is None and gt is not None and ok and close(obj, gt):
            first_correct = k
    # single-sample@0.8 = sampel index 0
    s0 = extract_code(lines[1]["text"]) if len(lines) > 1 else ""
    r0 = solve(s0) if s0 else None
    single_ok = bool(r0 and r0.get("obj") is not None and gt is not None and close(r0["obj"], gt))
    # majority vote (self-consistency) atas nilai runnable, dgn cluster toleransi
    picked = None
    if objs:
        clusters = []  # (repr_value, count)
        for v in objs:
            for cl in clusters:
                if close(v, cl[0]):
                    cl[1] += 1; break
            else:
                clusters.append([v, 1])
        clusters.sort(key=lambda x: -x[1])
        picked = clusters[0][0]
    maj_ok = bool(picked is not None and gt is not None and close(picked, gt))
    oracle_ok = first_correct is not None
    return {"pid": meta["pid"], "gt": gt, "n_runnable": len(objs),
            "single_ok": single_ok, "majority_ok": maj_ok, "oracle_ok": oracle_ok}


def main():
    files = sorted(glob.glob(f"{GEN}/*.jsonl"))
    print(f"{len(files)} soal (847 always-wrong) x 50 sampel -> re-solve...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for i, r in enumerate(ex.map(process, files), 1):
            rows.append(r)
            if i % 50 == 0:
                print(f"  {i}/{len(files)}", flush=True)

    st = {f"{b}#{it['i']}": it["status"]
          for b, bb in json.load(open(R0))["benchmarks"].items() for it in bb["details"]}

    def agg(rs, label):
        n = len(rs)
        return {"label": label, "n": n,
                "greedy_pass1": 0,
                "single@0.8": sum(r["single_ok"] for r in rs),
                "majority_vote": sum(r["majority_ok"] for r in rs),
                "oracle_pass50": sum(r["oracle_ok"] for r in rs),
                "single_pct": round(100 * sum(r["single_ok"] for r in rs) / n, 1),
                "majority_pct": round(100 * sum(r["majority_ok"] for r in rs) / n, 1),
                "oracle_pct": round(100 * sum(r["oracle_ok"] for r in rs) / n, 1)}

    wv = [r for r in rows if st.get(r["pid"]) == "wrong_value"]
    summary = {"all_847": agg(rows, "847 always-wrong"),
               "wrong_value_528": agg(wv, "wrong_value subset")}
    os.makedirs("results/passk", exist_ok=True)
    json.dump(summary, open("results/passk/verifier_bestofn.json", "w"), indent=1)
    with open("results/passk/verifier_per_problem.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pid", "gt", "n_runnable", "single_ok", "majority_ok", "oracle_ok"])
        w.writeheader(); w.writerows(rows)

    print("\n" + "=" * 60)
    for key in ["all_847", "wrong_value_528"]:
        s = summary[key]
        print(f"[{s['label']}] N={s['n']}")
        print(f"  greedy pass@1     : 0 (0%)  <- semua salah greedy (by construction)")
        print(f"  single-sample@0.8 : {s['single@0.8']} ({s['single_pct']}%)")
        print(f"  MAJORITY-VOTE     : {s['majority_vote']} ({s['majority_pct']}%)  <- verifier tanpa oracle")
        print(f"  oracle pass@50    : {s['oracle_pass50']} ({s['oracle_pct']}%)  <- batas atas")
    print("=" * 60)
    print("-> results/passk/verifier_bestofn.json + verifier_per_problem.csv")


if __name__ == "__main__":
    main()
