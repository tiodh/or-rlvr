"""
Uji pemulihan LANJUTAN pada item yang masih 'rusak' setelah 2 fix sebelumnya.

Yang sudah dipulihkan:
  - 813 exec_fail  -> segfault writeProblem (bug KITA di SCIP_TEMPLATE)
  - ~229 infeasible -> addVar('obj') default lb=0 memblokir optimum NEGATIF

Pertanyaan sekarang: dari ~4.172 sisa, masih ada artefak sistematis yang terlewat?
Empat hipotesis, diuji BERTINGKAT (tiap tingkat menambah satu pelonggaran) supaya
ketahuan pelonggaran MANA yang menyelamatkan item -- bukan sekadar "pulih".

  T1 baseline  : apa adanya (kontrol; harus 0% pulih, kalau tidak ada yg salah di uji)
  T2 obj bebas : addVar('obj') -> lb=-inf            (optimum negatif)
  T3 + feastol : toleransi kelayakan 1e-6 -> 1e-4    (numerik nonlinear)
  T4 + ub      : SEMUA var tanpa ub diberi ub besar  (unbounded krn var tak dibatasi)

T4 penting: pola unbounded yang teridentifikasi adalah variabel keputusan muncul di
objektif tapi TIDAK PERNAH dibatasi (mis. UnitsA/B/C bebas naik). Kalau memberi ub
buatan membuatnya 'optimal', itu BUKAN pemulihan -- jawabannya cuma menempel di ub
buatan kita, artinya modelnya memang tak menentukan solusi. T4 dipakai untuk
MEMBUKTIKAN cacatnya, bukan untuk menyelamatkannya.

Pakai: .venv/bin/python tools/recover_broken.py --n 250
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orlib.data.dataset import get_code  # noqa: E402

TPL = '''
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

BIG_UB = 1e6
_OBJ = re.compile(r"addVar\(\s*(['\"])obj\1\s*\)")
_OBJ_KW = re.compile(r"addVar\(\s*name\s*=\s*(['\"])obj\1\s*\)")
# addVar(...) yang TIDAK menyebut ub= dan bukan variabel 'obj'
_VAR_NO_UB = re.compile(r"addVar\((?![^)]*\bub\s*=)([^)]*)\)")


def patch(code: str, obj_free: bool, feastol: float | None, add_ub: bool) -> str:
    if obj_free:
        code = _OBJ.sub("addVar('obj', lb=None)", code)
        code = _OBJ_KW.sub("addVar(name='obj', lb=None)", code)
    if add_ub:
        def _add(m):
            inner = m.group(1)
            if re.search(r"['\"]obj['\"]", inner):
                return m.group(0)          # 'obj' sudah ditangani obj_free
            sep = ", " if inner.strip() else ""
            return f"addVar({inner}{sep}ub={BIG_UB})"
        code = _VAR_NO_UB.sub(_add, code)
    if feastol is not None:
        code = re.sub(r"(\w+)\.optimize\(\)",
                      rf'\1.setParam("numerics/feastol", {feastol})\n\1.optimize()',
                      code, count=1)
    return code


TIERS = [
    ("T1 baseline",   dict(obj_free=False, feastol=None, add_ub=False)),
    ("T2 obj lb=-inf", dict(obj_free=True,  feastol=None, add_ub=False)),
    ("T3 +feastol",   dict(obj_free=True,  feastol=1e-4, add_ub=False)),
    ("T4 +ub buatan", dict(obj_free=True,  feastol=1e-4, add_ub=True)),
]


def run(args):
    i, code, kw = args
    tmp = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(TPL.format(code=patch(code, **kw)))
            tmp = f.name
        p = subprocess.run([sys.executable, tmp], capture_output=True,
                           text=True, timeout=20)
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
    ap.add_argument("--n", type=int, default=250)
    args = ap.parse_args()

    data = json.load(open("data/resocratic_29k.json"))
    gt = {}
    with open("data/resocratic_29k_gt.jsonl") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                gt[r["i"]] = r

    pools = {
        "infeasible": [i for i, r in gt.items()
                       if r["status"] in ("infeasible", "inforunbd")],
        "unbounded": [i for i, r in gt.items() if r["status"] == "unbounded"],
        "exec_fail": [i for i, r in gt.items() if r["status"] == "exec_fail"],
    }

    INF = 1e19
    for label, pool in pools.items():
        samp = pool[:args.n]
        if not samp:
            continue
        print("\n" + "=" * 74)
        print(f"{label.upper()}  (populasi {len(pool)}, diuji {len(samp)})")
        print("=" * 74)
        print(f"{'tingkat':<16}{'optimal':>9}{'%':>7}{'infeas':>8}{'unbnd':>7}"
              f"{'crash':>7}   catatan")
        prev = set()
        for name, kw in TIERS:
            res = Counter()
            good = set()
            objs = []
            with ThreadPoolExecutor(max_workers=5) as ex:
                for i, r in ex.map(run, [(i, get_code(data[i]), kw) for i in samp]):
                    if r is None:
                        res["crash"] += 1
                        continue
                    st = r["status"]
                    if st == "optimal":
                        v = r["objval"]
                        # 1e20 = infinity SCIP, BUKAN optimum. Jangan dihitung pulih.
                        if v is None or abs(v) >= INF:
                            res["unbounded"] += 1
                            continue
                        res["optimal"] += 1
                        good.add(i)
                        objs.append(v)
                    elif st in ("infeasible", "inforunbd"):
                        res["infeasible"] += 1
                    elif st in ("unbounded",):
                        res["unbounded"] += 1
                    else:
                        res[st] += 1
            new = len(good - prev)
            note = f"+{new} baru" if new else "-"
            if name == "T4 +ub buatan" and new:
                note += "  <- ub BUATAN: bukan pemulihan sah"
            print(f"{name:<16}{res['optimal']:>9}{100*res['optimal']/len(samp):>6.1f}%"
                  f"{res['infeasible']:>8}{res['unbounded']:>7}{res['crash']:>7}   {note}")
            prev |= good


if __name__ == "__main__":
    main()
