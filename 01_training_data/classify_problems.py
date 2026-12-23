"""
BAGIAN 1 — Pengelompokan soal ke kelas Operations Research kanonik.

Menjawab: kelas mana yang ADA di data latih, kelas mana yang hanya muncul di
benchmark (out-of-distribution), dan berapa besar model matematika yang dituntut
tiap kelas.

SUMBER TIAP ANGKA (penting, karena kualitasnya BERBEDA):

  Data latih (ReSocratic)
    kelas       : diklasifikasi dari teks soal (heuristik, lihat di bawah)
    linearitas  : field `type` -> GROUND TRUTH
    n_variabel  : field `var_num` -> GROUND TRUTH
    n_constraint: dihitung dari `code_solution` via AST -> GROUND TRUTH

  Benchmark
    kelas       : diklasifikasi dari teks soal (heuristik)
    linearitas  : optibench/nl4opt punya field `type` -> GROUND TRUTH;
                  sisanya DIPERKIRAKAN dari kode yang DIGENERATE model
    n_var/n_cons: HANYA tersedia dari kode yang DIGENERATE model -> PROXY,
                  bukan ground truth. Benchmark tidak menyediakan kode referensi.

  Proxy itu bias: kalau model gagal mencacah, angkanya ikut kecil. Karena itu
  untuk benchmark dilaporkan angka dari jawaban yang BENAR saja bila ada
  (lebih dekat ke kebutuhan sesungguhnya), dan ditandai jelas.

KLASIFIKASI: aturan berpola atas teks soal, diurut dari yang PALING SPESIFIK.
Ini heuristik, bukan kebenaran mutlak -- porsi 'tak terklasifikasi' ikut
dilaporkan supaya pembaca tahu seberapa jauh ia bisa dipercaya.

Output: logs/problem_classes.json
Pakai : .venv/bin/python 01_training_data/classify_problems.py
"""
import json
import os
import re
import sys
from collections import Counter, defaultdict
from statistics import median

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.analyze_components import structure, extract_code  # noqa: E402

BENCH = ["optibench", "nl4opt", "mamo_easy", "mamo_complex", "industryor", "optmath"]
GEN_TAG = "rlvr_graded_8k"
CACHE = "results/.cache__checkpoints__rlvr_instruct_graded__final__vllm__{}.jsonl"

# (nama kelas, regex). URUTAN PENTING: paling spesifik lebih dulu.
RULES = [
    ("Job-shop / makespan", r"\bmakespan\b|\bjob\s*shop\b|\bjobs?\b.{0,40}\bmachines?\b|\boperations?\b.{0,30}\bprecedence\b"),
    ("Penjadwalan tenaga kerja", r"\bshifts?\b|\bstaffing\b|\bfull-?time\b|\bpart-?time\b|\bnurses?\b|\bemployees? (?:required|needed)\b"),
    ("Transportasi / distribusi", r"\bdistribution cent|\bwarehouse|\bshipping cost|\btransport\w*\b|\bfrom .{0,25}(?:plants?|depots?|sources?) to\b|\bsupply\b.{0,40}\bdemand\b"),
    ("Lokasi fasilitas", r"\bopen(?:ing)? (?:a |the )?(?:facilit|plant|warehouse|store)|\bwhich locations?\b|\bfixed cost of opening\b"),
    ("Diet / blending", r"\bprotein\b|\bcalor|\bnutrit|\bdiet\b|\bblend\w*\b|\bvitamin\b|\bmixture of\b"),
    ("Knapsack / seleksi", r"\bknapsack\b|\bselect (?:at most|no more than)\b|\bwhich (?:items|projects) to (?:select|choose)\b|\bcapacity of the (?:bag|container)\b"),
    ("Bin packing / cutting stock", r"\bbin pack|\bcutting stock\b|\brolls?\b.{0,25}\bcut\b|\bpack .{0,20}into bins\b"),
    ("Portofolio / investasi", r"\binvest\w*\b|\bportfolio\b|\breturn on\b|\bstocks?\b|\bbonds?\b"),
    ("Inventori / lot sizing", r"\binventory\b|\bholding cost\b|\breorder\b|\blot siz"),
    ("Aliran jaringan", r"\bnetwork flow\b|\bnodes?\b.{0,25}\barcs?\b|\bflow (?:through|along) the network\b"),
    ("Penugasan", r"\bassign\w*\b.{0,40}\b(?:each|every)\b|\bone-to-one\b|\bmatch\w*\b.{0,25}\bworkers?\b"),
    ("Cakupan (set covering)", r"\bcover\w*\b.{0,40}\b(?:at least one|every|each)\b|\bset cover"),
    ("Desain geometris", r"\bradius\b|\bcircular\b|\bdimensions?\b|\bvolume of\b|\barea of the\b|\brectangular\b"),
    ("Perencanaan produksi", r"\bproduce\b|\bmanufactur\w*\b|\bprofit (?:per|of) (?:each|unit)\b|\braw material\b|\bproduction\b"),
    ("Alokasi sumber daya", r"\ballocat\w*\b|\bbudget\b|\bresources?\b|\bhours? (?:among|between)\b"),
]


def classify(q):
    for name, pat in RULES:
        if re.search(pat, q, re.I):
            return name
    return "Tak terklasifikasi"


def load_bench(b):
    d = json.load(open(f"data/benchmarks/{b}.json"))
    return d if isinstance(d, list) else d.get("data", list(d.values())[0])


def main():
    report = {}

    # ---------- DATA LATIH (ground truth penuh) ----------
    tr = json.load(open("data/resocratic_29k_final.json"))
    cls = defaultdict(lambda: {"n": 0, "lin": 0, "vars": [], "cons": []})
    print("Menghitung constraint data latih dari code_solution (AST)...", flush=True)
    for i, it in enumerate(tr):
        c = classify(it["question"])
        e = cls[c]
        e["n"] += 1
        e["lin"] += ("nonlinear" not in str(it.get("type", "")))
        e["vars"].append(it["var_num"])
        st = structure(it.get("code_solution", ""))
        if st:
            e["cons"].append(st["n_cons"])
        if i % 5000 == 0:
            print(f"  {i}/{len(tr)}", flush=True)

    train = {}
    for c, e in cls.items():
        train[c] = {
            "n": e["n"], "pct": round(100 * e["n"] / len(tr), 1),
            "linear_pct": round(100 * e["lin"] / e["n"], 1),
            "var_median": median(e["vars"]) if e["vars"] else None,
            "cons_median": median(e["cons"]) if e["cons"] else None,
        }
    report["_train"] = {"total": len(tr), "classes": train}

    # ---------- BENCHMARK ----------
    for b in BENCH:
        items = load_bench(b)
        gpath = f"results/vllm/{GEN_TAG}/{b}.jsonl"
        gens, status = [], {}
        if os.path.exists(gpath):
            raw = [json.loads(l) for l in open(gpath) if l.strip()]
            gens = raw[1:] if raw and "_meta" in raw[0] else raw
        if os.path.exists(CACHE.format(b)):
            status = {json.loads(l)["i"]: json.loads(l)["status"]
                      for l in open(CACHE.format(b)) if l.strip()}

        cls = defaultdict(lambda: {"n": 0, "lin_gt": 0, "has_gt": 0,
                                   "vars_ok": [], "cons_ok": [],
                                   "vars_all": [], "cons_all": [], "ok": 0})
        for i, it in enumerate(items):
            c = classify(it["question"])
            e = cls[c]
            e["n"] += 1
            t = it.get("type")
            if t:
                e["has_gt"] += 1
                e["lin_gt"] += ("nonlinear" not in str(t))
            if i < len(gens):
                st = structure(extract_code(gens[i].get("text", "")))
                if st and st["n_var"]:
                    e["vars_all"].append(st["n_var"])
                    e["cons_all"].append(st["n_cons"])
                    if status.get(i) == "correct":
                        e["ok"] += 1
                        e["vars_ok"].append(st["n_var"])
                        e["cons_ok"].append(st["n_cons"])

        out = {}
        for c, e in cls.items():
            out[c] = {
                "n": e["n"], "pct": round(100 * e["n"] / len(items), 1),
                "linear_pct": (round(100 * e["lin_gt"] / e["has_gt"], 1)
                               if e["has_gt"] else None),
                "n_correct": e["ok"],
                "acc": round(100 * e["ok"] / e["n"], 1) if e["n"] else None,
                # dari jawaban BENAR (paling dekat ke kebutuhan sesungguhnya)
                "var_median_ok": median(e["vars_ok"]) if e["vars_ok"] else None,
                "cons_median_ok": median(e["cons_ok"]) if e["cons_ok"] else None,
                # dari SEMUA jawaban (termasuk yang gagal mencacah)
                "var_median_all": median(e["vars_all"]) if e["vars_all"] else None,
                "cons_median_all": median(e["cons_all"]) if e["cons_all"] else None,
            }
        report[b] = {"total": len(items), "classes": out}

    json.dump(report, open("logs/problem_classes.json", "w"), indent=1)

    # ---------- ringkasan layar ----------
    print("\n" + "=" * 78)
    print("DATA LATIH — ReSocratic (ground truth penuh)")
    print("=" * 78)
    print(f"{'kelas':<30}{'n':>7}{'%':>7}{'linear%':>9}{'var':>6}{'cons':>6}")
    for c, e in sorted(train.items(), key=lambda x: -x[1]["n"]):
        print(f"{c:<30}{e['n']:>7}{e['pct']:>7}{e['linear_pct']:>9}"
              f"{str(e['var_median']):>6}{str(e['cons_median']):>6}")

    for b in BENCH:
        print("\n" + "=" * 78)
        print(f"{b.upper()} (n={report[b]['total']})")
        print("=" * 78)
        print(f"{'kelas':<30}{'n':>6}{'%':>7}{'akurasi':>9}{'var*':>6}{'cons*':>7}")
        for c, e in sorted(report[b]["classes"].items(), key=lambda x: -x[1]["n"]):
            print(f"{c:<30}{e['n']:>6}{e['pct']:>7}{str(e['acc'])+'%':>9}"
                  f"{str(e['var_median_ok']):>6}{str(e['cons_median_ok']):>7}")
        print("  * var/cons = median dari kode yang DIGENERATE & BENAR (proxy)")

    print("\n-> logs/problem_classes.json")


if __name__ == "__main__":
    main()
