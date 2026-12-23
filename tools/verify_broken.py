"""
VERIFIKASI: apakah 4.401 item infeasible/unbounded benar-benar cacat DATA,
atau sebagian adalah artefak cara kode referensi ditulis / setelan SCIP kita?

Klaim "datanya rusak" sebelumnya hanya didasarkan pada 4 contoh. Itu anekdot.
Skrip ini menguji seluruh populasi, dgn tiga uji yang bisa MEMBANTAH klaim itu:

UJI 1 (struktural, unbounded) -- hitung constraint SELAIN yang mendefinisikan obj.
  ReSocratic menulis: obj = addVar('obj'); addCons(obj == <ekspresi>); setObjective(obj)
  Jadi 1 addCons = HANYA pendefinisi objektif = model tanpa batasan sama sekali
  -> unbounded itu SAH secara matematis, solver mana pun akan setuju.
  Kalau banyak yang punya >1 constraint, klaimku salah.

UJI 2 (eksekusi, infeasible) -- `addVar('obj')` di PySCIPOpt default lb=0, artinya
  nilai objektif DIPAKSA >= 0. Kalau optimum sebenarnya negatif -> infeasible PALSU.
  Uji: jalankan ulang dgn obj lb=-infinity. Yang berubah jadi optimal = BUKAN data
  rusak, melainkan artefak penulisan yang bisa dipulihkan.

UJI 3 (eksekusi, infeasible) -- toleransi numerik. Constraint kesetaraan nonlinear
  (mis. pi*r^2*h == V) bisa divonis infeasible karena numerik, bukan karena mustahil.
  Uji: longgarkan feastol SCIP 1e-6 -> 1e-4. Yang pulih = masalah setelan KITA.

Pakai: .venv/bin/python tools/verify_broken.py --n 300
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orlib.data.dataset import get_code  # noqa: E402

# CATATAN: pyscipopt.Model adalah kelas Cython -> TIDAK bisa di-monkeypatch
# (percobaan pertama gagal 300/300 karena ini). Jadi kode referensi ditambal
# secara TEKSTUAL sebelum dijalankan.
PATCHED = '''
import sys, json, math
from pyscipopt import Model
import pyscipopt

{code}

try:
    r = {{"status": model.getStatus(),
          "objval": model.getObjVal() if model.getStatus() == "optimal" else None}}
    print("SCIP_RESULT:" + json.dumps(r))
    sys.stdout.flush()
except Exception as e:
    print("SCIP_ERROR:" + str(e), file=sys.stderr)
'''

_OBJ_PAT = re.compile(r"addVar\(\s*(['\"])obj\1\s*\)")
_OBJ_KW = re.compile(r"addVar\(\s*name\s*=\s*(['\"])obj\1\s*\)")


def patch_code(code: str, feastol: float) -> str:
    """(a) obj boleh negatif (lb=-inf); (b) feastol dilonggarkan sebelum optimize()."""
    code = _OBJ_PAT.sub("addVar('obj', lb=None)", code)
    code = _OBJ_KW.sub("addVar(name='obj', lb=None)", code)
    code = re.sub(r"(\w+)\.optimize\(\)",
                  rf'\1.setParam("numerics/feastol", {feastol})\n\1.optimize()',
                  code, count=1)
    return code


def count_real_cons(code: str) -> int:
    """Constraint SELAIN pendefinisi objektif (addCons(obj == ...))."""
    n = 0
    for line in code.split("\n"):
        s = line.strip()
        if not s.startswith("model.addCons") and not s.startswith("addCons"):
            continue
        if re.search(r"addCons\(\s*obj\s*==", s):
            continue          # ini cuma menyalin objektif ke variabel obj
        n += 1
    return n


def rerun(args):
    i, code, feastol = args
    tmp = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(PATCHED.format(code=patch_code(code, feastol)))
            tmp = f.name
        p = subprocess.run([sys.executable, tmp], capture_output=True,
                           text=True, timeout=30)
        for ln in p.stdout.split("\n"):
            if ln.startswith("SCIP_RESULT:"):
                return i, json.loads(ln[len("SCIP_RESULT:"):])
        return i, None
    except Exception:
        return i, None
    finally:
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="sampel per kategori utk uji eksekusi")
    args = ap.parse_args()

    data = json.load(open("data/resocratic_29k.json"))
    gt = {}
    with open("data/resocratic_29k_gt.jsonl") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                gt[r["i"]] = r

    unb = [i for i, r in gt.items() if r["status"] == "unbounded"]
    inf = [i for i, r in gt.items() if r["status"] in ("infeasible", "inforunbd")]
    print(f"unbounded={len(unb)}  infeasible={len(inf)}\n")

    # ---------- UJI 1: struktural, SELURUH populasi unbounded ----------
    print("=" * 72)
    print("UJI 1 — UNBOUNDED: berapa constraint nyata (selain pendefinisi obj)?")
    print("=" * 72)
    c = Counter(count_real_cons(get_code(data[i])) for i in unb)
    zero = c[0]
    print(f"{'jml constraint':<18}{'item':>8}{'%':>8}")
    for k in sorted(c):
        print(f"{k:<18}{c[k]:>8}{100*c[k]/len(unb):>7.1f}%")
    print(f"\n=> {zero}/{len(unb)} ({100*zero/len(unb):.1f}%) benar-benar TANPA constraint.")
    print("   Maximize/minimize tanpa batasan = tak hingga. SAH secara matematis:")
    print("   solver APA PUN (Gurobi sekalipun) akan memvonis UNBOUNDED.")
    if zero < len(unb):
        print(f"   !! {len(unb)-zero} item PUNYA constraint tapi tetap unbounded -> perlu dilihat.")

    # ---------- UJI 2+3: eksekusi ulang, infeasible ----------
    print("\n" + "=" * 72)
    print(f"UJI 2+3 — INFEASIBLE: jalankan ulang {min(args.n, len(inf))} item dgn")
    print("          (a) obj lb=-inf  (b) feastol dilonggarkan 1e-6 -> 1e-4")
    print("=" * 72)
    for label, pool in (("INFEASIBLE", inf), ("UNBOUNDED", unb)):
        samp = pool[:args.n]
        res = Counter()
        recovered = []
        with ThreadPoolExecutor(max_workers=12) as ex:
            for i, r in ex.map(rerun, [(i, get_code(data[i]), 1e-4) for i in samp]):
                if r is None:
                    res["crash/timeout"] += 1
                else:
                    st = r["status"]
                    res[st] += 1
                    if st == "optimal":
                        recovered.append((i, r["objval"]))
        print(f"\n--- {label}: {len(samp)} item dijalankan ulang ---")
        print(f"{'status setelah ditambal':<32}{'item':>8}{'%':>8}")
        for k, v in res.most_common():
            print(f"{k:<32}{v:>8}{100*v/len(samp):>7.1f}%")
        n_rec = len(recovered)
        print(f"=> PULIH jadi optimal: {n_rec}/{len(samp)} ({100*n_rec/len(samp):.1f}%)")
        if res["crash/timeout"] > len(samp) * 0.5:
            print("   !! MAYORITAS CRASH -> uji ini TIDAK SAHIH. Jangan simpulkan apa pun.")
        elif n_rec:
            print(f"   contoh pulih (i, objval): {recovered[:5]}")
            print("   -> BUKAN data rusak: artefak `addVar('obj')` (lb=0 memaksa objektif")
            print("      >= 0) atau toleransi numerik. Bisa dipulihkan, JANGAN dibuang.")
        else:
            print("   -> tak ada yang pulih: vonis solver SAH, modelnya memang cacat.")


if __name__ == "__main__":
    main()
