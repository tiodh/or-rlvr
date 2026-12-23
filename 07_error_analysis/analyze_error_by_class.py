"""
Analisis KESALAHAN dikaitkan dengan CAKUPAN KELAS di data latih.

Pertanyaan: apakah kelas yang ABSEN di data latih gagal dengan cara yang BERBEDA
dibanding kelas yang ADA tapi skalanya lebih besar?

Kalau ya, obatnya berbeda:
  - kelas ABSEN gagal di "tidak tahu bentuknya"     -> butuh DATA kelas itu
  - kelas ADA gagal di "tidak sanggup skalanya"     -> butuh data LEBIH BESAR
  - kelas ADA gagal di "salah isi"                  -> butuh reward lebih tajam

Sumber: status per soal (hasil eksekusi SCIP) + kelas dari classify_problems.py.

Output: logs/error_by_class.json
Pakai : .venv/bin/python 07_error_analysis/analyze_error_by_class.py
"""
import json
import os
import sys
from collections import Counter, defaultdict
from statistics import median

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.classify_problems import classify, load_bench  # noqa: E402
from scripts.analyze_components import structure, extract_code  # noqa: E402

BENCH = ["optibench", "nl4opt", "mamo_easy", "mamo_complex", "industryor", "optmath"]
CACHE = "results/.cache__checkpoints__rlvr_instruct_graded__final__vllm__{}.jsonl"
GEN = "results/vllm/rlvr_graded_8k/{}.jsonl"

ERRS = ["correct", "wrong_value", "exec_error", "infeasible",
        "unbounded", "format_error", "syntax_error"]


def main():
    train_pct = {c: e["pct"] for c, e in
                 json.load(open("logs/problem_classes.json"))["_train"]["classes"].items()}

    # kelas -> status -> jumlah  (digabung lintas benchmark)
    agg = defaultdict(Counter)
    # per benchmark, untuk rincian
    per_bench = defaultdict(lambda: defaultdict(Counter))
    sizes = defaultdict(list)     # kelas -> ukuran model matematika yg DIGENERATE

    for b in BENCH:
        items = load_bench(b)
        status = {json.loads(l)["i"]: json.loads(l)["status"]
                  for l in open(CACHE.format(b)) if l.strip()}
        raw = [json.loads(l) for l in open(GEN.format(b)) if l.strip()]
        gens = raw[1:] if raw and "_meta" in raw[0] else raw

        for i, it in enumerate(items):
            c = classify(it["question"])
            st = status.get(i)
            if not st:
                continue
            agg[c][st] += 1
            per_bench[b][c][st] += 1
            if i < len(gens):
                s = structure(extract_code(gens[i].get("text", "")))
                if s and s["n_var"]:
                    sizes[c].append(s["n_var"])

    # kelompokkan kelas menurut cakupan di data latih
    def band(c):
        p = train_pct.get(c, 0.0)
        if p < 0.1:
            return "ABSEN (<0,1%)"
        if p < 1.0:
            return "LANGKA (0,1–1%)"
        if p < 10.0:
            return "ADA (1–10%)"
        return "DOMINAN (>10%)"

    rows = []
    for c, cnt in agg.items():
        n = sum(cnt.values())
        rows.append({
            "kelas": c, "n": n, "train_pct": train_pct.get(c, 0.0), "band": band(c),
            "acc": round(100 * cnt["correct"] / n, 1),
            "wrong_value": round(100 * cnt["wrong_value"] / n, 1),
            "exec_error": round(100 * cnt["exec_error"] / n, 1),
            "infeasible": round(100 * (cnt["infeasible"] + cnt["unbounded"]) / n, 1),
            "format": round(100 * (cnt["format_error"] + cnt["syntax_error"]) / n, 1),
            "var_median": median(sizes[c]) if sizes[c] else None,
        })
    rows.sort(key=lambda r: (r["train_pct"], -r["n"]))

    print("=" * 100)
    print("KESALAHAN PER KELAS — diurut dari yang PALING LANGKA di data latih")
    print("=" * 100)
    print(f"{'kelas':<28}{'latih%':>8}{'n':>6}{'akurasi':>9}"
          f"{'salah nilai':>12}{'exec err':>10}{'infeas':>8}{'format':>8}{'var':>6}")
    print("-" * 100)
    for r in rows:
        print(f"{r['kelas']:<28}{r['train_pct']:>8}{r['n']:>6}{r['acc']:>8}%"
              f"{r['wrong_value']:>11}%{r['exec_error']:>9}%{r['infeasible']:>7}%"
              f"{r['format']:>7}%{str(r['var_median']):>6}")

    # ---- agregat per band ----
    bands = defaultdict(Counter)
    bn = Counter()
    for c, cnt in agg.items():
        bands[band(c)] += cnt
        bn[band(c)] += sum(cnt.values())

    print("\n" + "=" * 100)
    print("TANDA TANGAN KESALAHAN menurut CAKUPAN KELAS di data latih")
    print("=" * 100)
    print(f"{'cakupan':<20}{'n soal':>9}{'akurasi':>10}{'salah nilai':>13}"
          f"{'exec err':>11}{'infeasible':>12}{'format':>9}")
    print("-" * 100)
    order = ["ABSEN (<0,1%)", "LANGKA (0,1–1%)", "ADA (1–10%)", "DOMINAN (>10%)"]
    band_out = {}
    for b_ in order:
        if b_ not in bands:
            continue
        c = bands[b_]
        n = bn[b_]
        row = {
            "n": n,
            "acc": round(100 * c["correct"] / n, 1),
            "wrong_value": round(100 * c["wrong_value"] / n, 1),
            "exec_error": round(100 * c["exec_error"] / n, 1),
            "infeasible": round(100 * (c["infeasible"] + c["unbounded"]) / n, 1),
            "format": round(100 * (c["format_error"] + c["syntax_error"]) / n, 1),
        }
        band_out[b_] = row
        print(f"{b_:<20}{n:>9}{row['acc']:>9}%{row['wrong_value']:>12}%"
              f"{row['exec_error']:>10}%{row['infeasible']:>11}%{row['format']:>8}%")

    json.dump({"per_class": rows, "per_band": band_out,
               "per_bench": {b: {c: dict(v) for c, v in d.items()}
                             for b, d in per_bench.items()}},
              open("logs/error_by_class.json", "w"), indent=1)
    print("\n-> logs/error_by_class.json")


if __name__ == "__main__":
    main()
