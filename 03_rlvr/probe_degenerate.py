"""
DETEKTOR SOLUSI DEGENERAT: apakah optimum tercapai dengan SEMUA variabel = 0?

Kenapa perlu, padahal detektor lb sudah ada:
  Detektor lb hanya menangkap kasus di mana batas buatan lb=0 MENEMPEL di optimum.
  Ada kelas cacat lain yang lolos: model yang optimumnya MEMANG 0, tapi tercapai
  dengan tidak melakukan apa-apa.

  Contoh nyata (item 0): "Design a rectangular box... minimize cost of material."
  Kode contoh menghasilkan status=optimal, objval=0.0 -- terlihat sah.
  Tapi variabelnya: s=0.0, h=0.0. Kotaknya BERUKURAN NOL. Biaya nol karena tidak
  ada yang dibuat. Constraint volumenya gagal memaksa ukuran minimum.
  Diuji 5/5 item ber-kunci 0.0 -> SEMUA degenerat.

Bahayanya untuk RLVR: kunci seperti ini mengajari model bahwa "jangan produksi
apa pun" = jawaban sempurna. Itu reward hacking yang tertanam di KUNCI JAWABAN --
model akan dihukum justru ketika ia membangun model yang benar.

Kriteria: status optimal DAN semua variabel keputusan (selain penampung `obj`)
bernilai ~0 -> DEGENERAT -> buang.
CATATAN: nol yang SAH tetap mungkin (mis. "minimalkan limbah" yang benar-benar bisa
nol dengan produksi berjalan). Karena itu yang diuji BUKAN objval==0, melainkan
apakah SELURUH variabel keputusan nol -- yaitu model yang tak melakukan apa pun.

Output: data/gt_degenerate.jsonl  {i, degenerate, n_vars, n_zero}
Pakai:  .venv/bin/python 03_rlvr/probe_degenerate.py --workers 12
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orlib.data.dataset import get_code  # noqa: E402

SRC = "data/resocratic_29k.json"
AS_IS = "data/backup_2026-07-12_gt_no-objfix.jsonl"
OUT = "data/gt_degenerate.jsonl"

TPL = '''
import sys, json, math
from pyscipopt import Model
import pyscipopt
{code}
try:
    vals = {{}}
    for v in model.getVars():
        vals[v.name] = model.getVal(v)
    print("VARS:" + json.dumps({{"obj": model.getObjVal(), "vars": vals}}))
    sys.stdout.flush()
except Exception as e:
    print("ERR:" + str(e), file=sys.stderr)
'''

EPS = 1e-9


def probe(args):
    i, code, timeout = args
    tmp = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(TPL.format(code=code))
            tmp = f.name
        p = subprocess.run([sys.executable, tmp], capture_output=True,
                           text=True, timeout=timeout)
        for ln in p.stdout.split("\n"):
            if ln.startswith("VARS:"):
                r = json.loads(ln[len("VARS:"):])
                dv = {k: v for k, v in r["vars"].items() if k != "obj"}
                if not dv:
                    return {"i": i, "degenerate": False, "n_vars": 0, "n_zero": 0}
                n_zero = sum(1 for v in dv.values() if abs(v) < EPS)
                return {"i": i, "degenerate": n_zero == len(dv),
                        "n_vars": len(dv), "n_zero": n_zero}
        return {"i": i, "degenerate": None, "n_vars": 0, "n_zero": 0}
    except Exception:
        return {"i": i, "degenerate": None, "n_vars": 0, "n_zero": 0}
    finally:
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--timeout", type=int, default=30)
    args = ap.parse_args()

    data = json.load(open(SRC))
    asis = {}
    with open(AS_IS) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                asis[r["i"]] = r

    # Hanya kandidat yang punya kunci (status ok) yang perlu diprobe.
    cand = [i for i, r in asis.items() if r["status"] == "ok"]

    done = set()
    if os.path.exists(OUT):
        with open(OUT) as f:
            for line in f:
                if line.strip():
                    done.add(json.loads(line)["i"])
        print(f"[deg] resume: {len(done)} sudah ada")

    todo = [(i, get_code(data[i]), args.timeout) for i in cand if i not in done]
    print(f"[deg] kandidat {len(cand)}, dikerjakan {len(todo)}, "
          f"{args.workers} worker\n", flush=True)

    stats = Counter()
    n = 0
    with open(OUT, "a") as fout, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(probe, t) for t in todo]
        for fut in as_completed(futs):
            r = fut.result()
            fout.write(json.dumps(r) + "\n")
            stats[str(r["degenerate"])] += 1
            n += 1
            if n % 500 == 0:
                fout.flush()
                os.fsync(fout.fileno())
                print(f"[deg] {n}/{len(todo)}  degenerat={stats['True']}", flush=True)
        fout.flush()
        os.fsync(fout.fileno())

    print(f"\n[deg] SELESAI. degenerat (semua var = 0): {stats['True']}")
    print(f"[deg] sehat: {stats['False']} | gagal probe: {stats['None']}")
    print(f"[deg] -> {OUT}")


if __name__ == "__main__":
    main()
