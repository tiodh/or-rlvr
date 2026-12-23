"""
Probe KONSISTENSI SEMANTIK data latih ReSocratic (22.290).

Heuristik berbasis-angka (rule-based, no-LLM):
  Level 2  question -> code : angka di soal yang TAK muncul di kode (parameter "hilang").
  Level 1  nl_solution //formula -> code : angka di formula reasoning yang tak ada di kode
           (transkripsi formula->kode tak cocok).

JUJUR = LOWER BOUND: menangkap DROP angka, TIDAK menangkap salah-assign
(angka ada tapi dipakai di tempat/variabel salah, spt silinder $2 dipakai sbg $3 --
angka 2 tetap muncul di kode utk 2*pi). Jadi angka ini batas-bawah cacat semantik.

Output: logs/semantic_consistency.json + logs/semantic_flagged.csv
"""
import csv
import json
import re
from collections import Counter

DATA = "data/resocratic_29k_final.json"
NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")


def nums(text):
    if not text:
        return set()
    t = text.replace(",", "")            # 1,000 -> 1000
    out = set()
    for m in NUM.finditer(t):
        try:
            out.add(round(float(m.group()), 6))
        except ValueError:
            pass
    return out


def formula_lines(nl):
    # baris '//' yang berisi ekspresi (punya operator/relasi) = formula, bukan prosa
    return "\n".join(l for l in (nl or "").splitlines()
                     if l.strip().startswith("//") and re.search(r"[*+\-<>=]", l))


def main():
    d = json.load(open(DATA))
    q_miss = nl_miss = 0
    flagged = []
    hist_q = Counter()
    for it in d:
        qn = nums(it["question"])
        cn = nums(it["code_solution"])
        fn = nums(formula_lines(it["nl_solution"]))
        q_absent = qn - cn                 # angka soal tak di kode
        f_absent = fn - cn                 # angka formula-reasoning tak di kode
        hist_q[len(q_absent)] += 1
        if q_absent:
            q_miss += 1
        if f_absent:
            nl_miss += 1
        if q_absent or f_absent:
            flagged.append({
                "question": it["question"][:80],
                "answer": it["answer"],
                "q_absent_from_code": sorted(q_absent),
                "formula_absent_from_code": sorted(f_absent),
            })

    n = len(d)
    summary = {
        "n": n,
        "q_absent_any": q_miss, "q_absent_pct": round(100 * q_miss / n, 2),
        "nl_formula_absent_any": nl_miss, "nl_formula_absent_pct": round(100 * nl_miss / n, 2),
        "either_flagged": len(flagged), "either_pct": round(100 * len(flagged) / n, 2),
        "hist_q_absent_count": {str(k): v for k, v in sorted(hist_q.items())},
    }
    json.dump(summary, open("logs/semantic_consistency.json", "w"), indent=1)
    with open("logs/semantic_flagged.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question", "answer", "q_absent_from_code", "formula_absent_from_code"])
        for r in flagged:
            w.writerow([r["question"], r["answer"],
                        "|".join(map(str, r["q_absent_from_code"])),
                        "|".join(map(str, r["formula_absent_from_code"]))])

    print(f"N={n}")
    print(f"Level 2  angka SOAL absen dari kode : {q_miss} ({summary['q_absent_pct']}%)")
    print(f"Level 1  angka FORMULA absen di kode: {nl_miss} ({summary['nl_formula_absent_pct']}%)")
    print(f"salah satu ter-flag                 : {len(flagged)} ({summary['either_pct']}%)")
    print("distribusi #angka-soal-absen:", summary["hist_q_absent_count"])
    print("\ncontoh (5):")
    for r in flagged[:5]:
        print(f"  q_absent={r['q_absent_from_code']} f_absent={r['formula_absent_from_code']} | {r['question'][:60]}")
    print("\n-> logs/semantic_consistency.json + logs/semantic_flagged.csv")


if __name__ == "__main__":
    main()
