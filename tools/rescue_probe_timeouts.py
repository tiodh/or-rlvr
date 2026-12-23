"""
SELAMATKAN item yang dibuang karena PROBE-nya gagal, bukan karena soalnya cacat.

MASALAH
-------
finalize_ground_truth.py membuang item dgn aturan:
    probe (lb dibebaskan) status != ok  ->  ill-posed  ->  buang

Untuk 169 item, probe-nya berstatus `exec_fail`. Ternyata itu bukan segfault
melainkan HANG: dengan lb=-inf, SCIP mencari selamanya (>120 dtk; probe pakai
batas 30 dtk). Membuang item karena ALAT DIAGNOSA KITA yang mati adalah alasan
yang tidak sah -- kunci as-is mereka valid.

Tapi hang itu sendiri MENCURIGAKAN: objektif yang meluncur ke minus tak hingga
memang membuat SCIP tak pernah konvergen. Jadi belum tentu layak diselamatkan.
Perlu tes yang PASTI SELESAI untuk memutuskan.

TES
---
Ganti lb=-inf menjadi lb = -1e12 (TERBATAS) + limits/time. Dijamin berhenti.

  optimum mentok tepat di -1e12  -> objektif meluncur ke bawah tanpa batas
                                    -> ill-posed -> tetap BUANG
  optimum di angka wajar,
     dan SAMA dgn kunci as-is    -> dinding lb=0 TIDAK menempel di optimum
                                    -> model sehat -> SELAMATKAN
  optimum di angka wajar,
     tapi BEDA dari kunci as-is  -> dinding lb=0 MENEMPEL -> ill-posed -> BUANG

Kunci yang diselamatkan tetap = hasil eksekusi APA ADANYA. Nilai dari tes ini
TIDAK PERNAH dipakai sebagai kunci -- ia cuma penentu buang/simpan.

Output: data/gt_rescue.jsonl  {i, verdict, as_is, probe_val}
Pakai:  .venv/bin/python tools/rescue_probe_timeouts.py --workers 8
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orlib.data.dataset import get_code  # noqa: E402

SRC = "data/resocratic_29k.json"
AUDIT = "data/gt_final_audit.json"
OUT = "data/gt_rescue.jsonl"

FLOOR = -1e12          # batas bawah TERBATAS -> dijamin konvergen
FLOOR_TOL = 1e-3       # dianggap "mentok di lantai" kalau dalam 0,1% dari FLOOR
REL_TOL = 1e-6

TPL = '''
import sys, json, math
from pyscipopt import Model
import pyscipopt
{code}
try:
    print("SCIP_RESULT:" + json.dumps({{
        "status": model.getStatus(),
        "objval": model.getObjVal() if model.getStatus() in ("optimal","timelimit") else None}}))
    sys.stdout.flush()
except Exception as e:
    print("ERR:" + str(e), file=sys.stderr)
'''

_OBJ = re.compile(r"addVar\(\s*(['\"])obj\1\s*\)")
_OBJ_KW = re.compile(r"addVar\(\s*name\s*=\s*(['\"])obj\1\s*\)")


def patch(code: str, tlim: int) -> str:
    code = _OBJ.sub(f"addVar('obj', lb={FLOOR})", code)
    code = _OBJ_KW.sub(f"addVar(name='obj', lb={FLOOR})", code)
    # limits/time -> SCIP berhenti sendiri, tak menggantung subprocess
    code = re.sub(r"(\w+)\.optimize\(\)",
                  rf'\1.setParam("limits/time", {tlim})\n\1.optimize()',
                  code, count=1)
    return code


def run(args):
    i, code, as_is, tlim = args
    tmp = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(TPL.format(code=patch(code, tlim)))
            tmp = f.name
        p = subprocess.run([sys.executable, tmp], capture_output=True,
                           text=True, timeout=tlim + 30)
        for ln in p.stdout.split("\n"):
            if ln.startswith("SCIP_RESULT:"):
                r = json.loads(ln[len("SCIP_RESULT:"):])
                v = r.get("objval")
                if v is None:
                    return {"i": i, "verdict": "buang: tak ada objval",
                            "as_is": as_is, "probe_val": None}
                # 1) mentok di lantai -> objektif meluncur tanpa batas
                if v <= FLOOR * (1 - FLOOR_TOL):
                    return {"i": i, "verdict": "buang: mentok lantai (unbounded)",
                            "as_is": as_is, "probe_val": v}
                # 2) sama dgn kunci as-is -> lb=0 tak menempel -> SEHAT
                if abs(v - as_is) / max(abs(v), abs(as_is), 1.0) < REL_TOL:
                    return {"i": i, "verdict": "SELAMATKAN",
                            "as_is": as_is, "probe_val": v}
                # 3) beda -> lb=0 menempel -> ill-posed
                return {"i": i, "verdict": "buang: lb menempel",
                        "as_is": as_is, "probe_val": v}
        return {"i": i, "verdict": "buang: probe gagal lagi",
                "as_is": as_is, "probe_val": None}
    except subprocess.TimeoutExpired:
        return {"i": i, "verdict": "buang: masih hang",
                "as_is": as_is, "probe_val": None}
    except Exception:
        return {"i": i, "verdict": "buang: error", "as_is": as_is, "probe_val": None}
    finally:
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--time-limit", type=int, default=120, help="limits/time SCIP (dtk)")
    args = ap.parse_args()

    data = json.load(open(SRC))
    audit = {a["i"]: a for a in json.load(open(AUDIT))}

    # HANYA yang dibuang karena probe-nya exec_fail (punya kunci as-is yang valid).
    targets = [i for i, a in audit.items()
               if a.get("why") == "lb-free exec_fail" and a.get("as_is") is not None]
    print(f"[rescue] {len(targets)} item dibuang krn probe exec_fail (punya kunci as-is)")
    print(f"[rescue] tes: obj lb = {FLOOR:.0e} (terbatas) + limits/time={args.time_limit}s\n",
          flush=True)

    stats = Counter()
    n = 0
    with open(OUT, "w") as fout, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run, (i, get_code(data[i]), audit[i]["as_is"],
                                args.time_limit)) for i in targets]
        for fut in as_completed(futs):
            r = fut.result()
            fout.write(json.dumps(r) + "\n")
            stats[r["verdict"]] += 1
            n += 1
            if n % 25 == 0:
                fout.flush()
                os.fsync(fout.fileno())
                print(f"[rescue] {n}/{len(targets)}  "
                      f"selamat={stats['SELAMATKAN']}", flush=True)
        fout.flush()
        os.fsync(fout.fileno())

    print("\n" + "=" * 64)
    print(f"{'vonis':<38}{'n':>6}{'%':>8}")
    print("=" * 64)
    for k, v in stats.most_common():
        print(f"{k:<38}{v:>6}{100*v/len(targets):>7.1f}%")
    print(f"\n-> {OUT}")
    print(f"DISELAMATKAN: {stats['SELAMATKAN']} item")


if __name__ == "__main__":
    main()
