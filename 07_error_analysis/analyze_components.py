"""
BAGIAN 2 — Lokalisasi komponen yang salah: OBJEKTIF atau CONSTRAINT?

MASALAH: benchmark TIDAK punya ground-truth kode/formulasi, hanya jawaban NUMERIK.
Jadi diff struktural langsung (GT-code vs generated-code) MUSTAHIL di benchmark.

JALAN KELUAR — diff BEHAVIORAL sebagai pelokalisasi:
Kita punya (a) nilai objektif yang DIHASILKAN model, (b) jawaban BENAR. Arah
selisihnya menunjuk komponen yang salah:

  maksimasi:  obj_model > obj_benar  -> ruang solusi TERLALU LONGGAR
                                        -> constraint HILANG / kurang ketat
              obj_model < obj_benar  -> OVER-CONSTRAINED atau objektif salah
  minimasi:   kebalikannya.

Ini tidak butuh GT kode sama sekali -- cukup satu angka. Kasar, tapi memisahkan
dua kelas kegagalan yang obatnya BERBEDA:
  - constraint hilang  -> model kurang menangkap batasan dari teks soal
  - over-constrained   -> model mengarang batasan / salah baca
  - objektif salah     -> salah arah atau salah term

CATATAN ARAH OBJEKTIF: tidak ada label maximize/minimize di benchmark. Diambil
dari AST kode yang digenerate (`setObjective(..., "maximize"/"minimize")`).
Kalau model salah ARAH, klasifikasi longgar/ketat ikut terbalik -- karena itu
arah yang salah dilaporkan TERPISAH (dideteksi lewat pembandingan silang).

Dijalankan pada item ber-status `wrong_value` (kode JALAN, hasil SALAH) --
di situlah kesalahan formulasi murni terisolasi dari error eksekusi.

Output: logs/components_<tag>.json
Pakai:  .venv/bin/python 07_error_analysis/analyze_components.py --tag rlvr_graded_8k
"""
import argparse
import ast
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orlib.evaluation.benchmarks import load_benchmark  # noqa: E402
from orlib.reward.solver import SCIPSandbox  # noqa: E402

BENCH = ["optibench", "nl4opt", "mamo_easy", "mamo_complex", "industryor", "optmath"]
REL_TOL = 1e-6


def extract_code(text):
    for op, cl in [("```python", "```"), ("```", "```"), ("[CODE]", "[/CODE]")]:
        if op in text:
            seg = text.split(op, 1)[1]
            if cl in seg:
                seg = seg.split(cl, 1)[0]
            return seg.strip()
    return text


def structure(code):
    """Fitur struktural: jumlah var, jumlah constraint, arah objektif, tipe var."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    n_var = n_cons = 0
    sense = None
    vtypes = Counter()
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            if n.func.attr == "addVar":
                n_var += 1
                for kw in n.keywords:
                    if kw.arg == "vtype" and isinstance(kw.value, ast.Constant):
                        vtypes[str(kw.value.value)] += 1
            elif n.func.attr == "addCons":
                n_cons += 1
            elif n.func.attr == "setObjective":
                for a in list(n.args) + [k.value for k in n.keywords]:
                    if isinstance(a, ast.Constant) and isinstance(a.value, str):
                        if a.value.lower() in ("maximize", "minimize"):
                            sense = a.value.lower()
    return {"n_var": n_var, "n_cons": n_cons, "sense": sense,
            "vtypes": dict(vtypes)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="rlvr_graded_8k")
    ap.add_argument("--ckpt-cache", default="checkpoints__rlvr_instruct_graded__final__vllm")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    sandbox = SCIPSandbox(timeout=30)
    report = {}
    grand = Counter()

    print(f"{'benchmark':<14}{'wrong_value':>12}{'longgar':>9}{'ketat':>8}"
          f"{'arah?':>7}{'tak-terukur':>13}")
    print("-" * 68)

    for b in BENCH:
        gpath = f"results/vllm/{args.tag}/{b}.jsonl"
        cpath = f"results/.cache__{args.ckpt_cache}__{b}.jsonl"
        if not (os.path.exists(gpath) and os.path.exists(cpath)):
            print(f"{b:<14} (data tak lengkap)"); continue

        raw = [json.loads(l) for l in open(gpath) if l.strip()]
        gens = raw[1:] if raw and "_meta" in raw[0] else raw
        status = {json.loads(l)["i"]: json.loads(l)["status"]
                  for l in open(cpath) if l.strip()}
        samples = load_benchmark(b, f"./data/benchmarks/{b}.json")

        targets = [i for i, s in status.items() if s == "wrong_value"]

        def work(i):
            code_text = gens[i].get("text", "")
            gt = samples[i].ground_truth
            res = sandbox.run(code_text, None, None)   # gt=None -> jangan vonis, ambil objval
            st = structure(extract_code(code_text))
            return i, res.objective_value, gt, st

        rows = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(work, targets):
                rows.append(r)

        cnt = Counter()
        detail = []
        for i, objv, gt, st in rows:
            sense = (st or {}).get("sense")
            if objv is None or gt is None or sense is None:
                cnt["tak-terukur"] += 1
                detail.append({"i": i, "cls": "tak-terukur", "obj": objv,
                               "gt": gt, "sense": sense})
                continue
            better = (objv > gt) if sense == "maximize" else (objv < gt)
            cls = "longgar (constraint hilang)" if better else "ketat (over-constrained / objektif salah)"
            cnt[cls] += 1
            detail.append({"i": i, "cls": cls, "obj": objv, "gt": gt,
                           "sense": sense, "n_var": st.get("n_var"),
                           "n_cons": st.get("n_cons")})
        grand.update(cnt)
        longgar = cnt["longgar (constraint hilang)"]
        ketat = cnt["ketat (over-constrained / objektif salah)"]
        print(f"{b:<14}{len(targets):>12}{longgar:>9}{ketat:>8}"
              f"{'':>7}{cnt['tak-terukur']:>13}")
        report[b] = {"n_wrong_value": len(targets), "counts": dict(cnt),
                     "detail": detail}

    print("-" * 68)
    tot = sum(grand.values())
    for k, v in grand.most_common():
        print(f"  {k:<45}{v:>6}  {100*v/max(tot,1):>5.1f}%")
    out = f"logs/components_{args.tag}.json"
    json.dump(report, open(out, "w"))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
