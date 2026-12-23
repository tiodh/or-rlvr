"""
UJI KRITIS: apakah 2.679 kunci jawaban bernilai 0.0 itu PALSU?

Sebabnya kecurigaan:
  Kode referensi ReSocratic menulis `obj = model.addVar('obj')`.
  Di PySCIPOpt, addVar default lb=0.0 -> variabel objektif DIPAKSA >= 0.
  Lalu `model.addCons(obj == <ekspresi>)` dan `setObjective(obj, "minimize")`.

  Untuk soal MINIMISASI yang optimum sebenarnya NEGATIF:
    - lb=0 tidak membuatnya infeasible (ekspresi bisa = 0 di suatu titik),
    - tapi SCIP akan berhenti di obj = 0 -> dilaporkan "optimal", objval = 0.0.
  Jadi 0.0 itu BUKAN jawaban benar, melainkan artefak JEPITAN batas bawah.

Kalau benar, kunci-kunci itu meracuni data yang kita anggap BERSIH -- jauh lebih
berbahaya daripada item yang jelas-jelas rusak (yang toh akan dibuang).

Uji: jalankan ulang item ber-answer 0.0 dengan obj lb=-inf.
  - jawaban tetap 0.0        -> kunci SAH, tak ada masalah.
  - jawaban berubah negatif  -> kunci LAMA PALSU. Harus diganti.

Pakai: .venv/bin/python 01_training_data/check_zero_answers.py --n 400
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

_OBJ = re.compile(r"addVar\(\s*(['\"])obj\1\s*\)")
_OBJ_KW = re.compile(r"addVar\(\s*name\s*=\s*(['\"])obj\1\s*\)")


def free_obj(code: str) -> str:
    code = _OBJ.sub("addVar('obj', lb=None)", code)
    return _OBJ_KW.sub("addVar(name='obj', lb=None)", code)


def run(args):
    i, code = args
    tmp = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(TPL.format(code=free_obj(code)))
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
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    data = json.load(open("data/resocratic_29k.json"))
    gt = {}
    with open("data/resocratic_29k_gt.jsonl") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                gt[r["i"]] = r

    zeros = [i for i, r in gt.items()
             if r["status"] == "ok" and r["answer"] == 0.0]
    # Kontrol: item ber-answer BUKAN 0 -- kalau ini pun berubah, patch-nya yang salah,
    # bukan kunci yang palsu. Tanpa kontrol, kita tak bisa membedakan keduanya.
    nonzero = [i for i, r in gt.items()
               if r["status"] == "ok" and r["answer"] not in (0.0,)][:args.n]

    print(f"kunci == 0.0 : {len(zeros)}  (diuji {min(args.n, len(zeros))})")
    print(f"kontrol != 0 : {len(nonzero)} (diuji {len(nonzero)})\n")

    for label, pool in (("ANSWER == 0.0", zeros[:args.n]),
                        ("KONTROL != 0", nonzero)):
        res = Counter()
        changed = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for i, r in ex.map(run, [(i, get_code(data[i])) for i in pool]):
                old = gt[i]["answer"]
                if r is None:
                    res["crash"] += 1
                    continue
                if r["status"] != "optimal":
                    res[f"jadi {r['status']}"] += 1
                    continue
                new = r["objval"]
                if new is None:
                    res["no objval"] += 1
                elif abs(new - old) < 1e-6:
                    res["SAMA"] += 1
                else:
                    res["BERUBAH"] += 1
                    changed.append((i, old, new))
        n = len(pool)
        print("=" * 66)
        print(f"{label}   (n={n})")
        print("=" * 66)
        for k, v in res.most_common():
            print(f"  {k:<20}{v:>6}  {100*v/n:>5.1f}%")
        if changed:
            print(f"  contoh berubah (i, lama -> baru):")
            for i, o, nw in changed[:8]:
                print(f"      {i:>6}: {o} -> {nw}")
        print()

    print("CARA BACA:")
    print("  - 'ANSWER == 0.0' banyak BERUBAH + kontrol hampir semua SAMA")
    print("       -> kunci 0.0 memang PALSU (artefak lb=0). Wajib diganti.")
    print("  - kedua-duanya banyak BERUBAH -> patch-nya yang salah, bukan kuncinya.")


if __name__ == "__main__":
    main()
