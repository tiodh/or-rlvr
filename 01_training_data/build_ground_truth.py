"""
Bangun KUNCI JAWABAN untuk data training RLVR (ReSocratic-29k).

MASALAH YANG DIPECAHKAN
-----------------------
ReSocratic-29k berisi: question, nl_solution, code_solution -- tapi TIDAK ada
nilai optimal jawabannya. Akibatnya `dataset.py` mengambil `item.get("answer")`
-> None untuk SEMUA 29.164 item. Lalu di `solver.py`:

    if ground_truth is not None:     # <- dilewati kalau None
        ... cek wrong_value ...

...pengecekan benar/salah DILEWATI, dan setiap kode yang sekadar JALAN dan
mengembalikan objective value langsung dinilai "correct" (L5 = 0.8).

Artinya reward tidak memverifikasi apa pun. GRPO akan belajar "hasilkan kode yang
jalan dan keluar angka", bukan "hasilkan model yang benar" -- jalan termudah ke
0.8 adalah MEMBUANG constraint sulit (constraint = risiko infeasible = L3 = 0.4).
Model jadi lebih sederhana dan lebih salah. RLVR tanpa reward yang verifiable.

SOLUSI
------
`code_solution` = kode PySCIPOpt referensi. Jalankan sekali -> nilai optimalnya
ITULAH kunci jawaban yang hilang. Dieksekusi lewat SCIPSandbox yang SAMA persis
dengan yang dipakai reward function, supaya kunci dan penilai sepakat soal apa
artinya "nilai objektif" (parser, timeout, template LP identik).

Output: data/resocratic_29k_gt.jsonl  (satu baris per item, tahan-crash)
        data/resocratic_29k_answer.json (dataset asli + kolom "answer")

Item yang kode referensinya gagal jalan / infeasible / timeout -> answer=None,
dan HARUS dibuang dari data training RLVR (tak ada kunci = tak bisa dinilai).

Pakai:
  .venv/bin/python 01_training_data/build_ground_truth.py            # semua
  .venv/bin/python 01_training_data/build_ground_truth.py --limit 60 # uji cepat
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orlib.reward.solver import SCIPSandbox  # noqa: E402
from orlib.data.dataset import get_code      # noqa: E402

SRC = "data/resocratic_29k.json"
OUT_JSONL = "data/resocratic_29k_gt.jsonl"
OUT_JSON = "data/resocratic_29k_answer.json"

SCIP_INF = 1e19   # >= ini = infinity SCIP, BUKAN nilai optimal

# ---------------------------------------------------------------------------
# PERBAIKAN IDIOM lb=0  (keputusan "Opsi B", 2026-07-12)
#
# Kode referensi ReSocratic menulis:   obj = model.addVar('obj')
# Di PySCIPOpt, addVar default lb=0.0 -> variabel objektif DIPAKSA >= 0.
# Padahal `obj` di sana cuma WADAH nilai objektif -- komentar mereka sendiri:
#   "## set objective as a variable (pyscipopt does not support non-linear objective)"
# Mereka tak bermaksud membatasi tandanya.
#
# Akibat bug ini, DUA hal terjadi diam-diam:
#   1. Soal ber-optimum NEGATIF -> SCIP mentok di dinding obj=0 lalu melapor
#      "optimal, objval=0.0". Kunci jawabannya PALSU (bukan jawaban, tapi dinding).
#      Terbukti: dari 400 kunci bernilai 0.0, 13,5% berubah jadi negatif besar
#      (mis. 0.0 -> -200000.0, 0.0 -> -980000.0) begitu lb dibebaskan.
#      KONTROL (400 kunci != 0): 99,8% TIDAK berubah -> tambalan ini tidak
#      mengacaukan kunci yang sudah benar.
#   2. Sebagian soal divonis infeasible palsu (~8% dari pool infeasible).
# Total terdampak ~590 item.
#
# Ini memperbaiki BUG IDIOM PySCIPOpt, bukan mengubah rumusan matematis soal.
# TAPI ini penyimpangan dari kode rilis ReSocratic -> WAJIB ditulis di paper.
# File dataset asli TIDAK diubah; tambalan hanya pada salinan sementara.
# ---------------------------------------------------------------------------
_OBJ_POS = re.compile(r"addVar\(\s*(['\"])obj\1\s*\)")
_OBJ_KW = re.compile(r"addVar\(\s*name\s*=\s*(['\"])obj\1\s*\)")


def fix_obj_lb(code: str) -> str:
    """Bebaskan batas bawah variabel penampung objektif (lb 0 -> -inf)."""
    code = _OBJ_POS.sub("addVar('obj', lb=None)", code)
    code = _OBJ_KW.sub("addVar(name='obj', lb=None)", code)
    return code


def solve_one(args):
    i, code, timeout, apply_fix = args
    sandbox = SCIPSandbox(timeout=timeout)
    if not code.strip():
        return {"i": i, "status": "no_code", "answer": None}
    if apply_fix:
        code = fix_obj_lb(code)
    res = sandbox._execute_with_timeout(code)
    if res is None:
        # None = timeout ATAU runtime error ATAU tak ada baris SCIP_RESULT
        return {"i": i, "status": "exec_fail", "answer": None}
    status = (res.get("status") or "").lower()
    objval = res.get("objval")
    if status in ("infeasible", "unbounded", "inforunbd"):
        return {"i": i, "status": status, "answer": None}
    if objval is None:
        return {"i": i, "status": "no_objval", "answer": None}
    # 1e20 = infinity SCIP menyamar jadi "optimal". Bukan kunci yang sah.
    if abs(float(objval)) >= SCIP_INF:
        return {"i": i, "status": "inf_objval", "answer": None}
    return {"i": i, "status": "ok", "answer": float(objval)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="uji cepat: n item pertama")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--timeout", type=int, default=30)
    ap.add_argument("--out-jsonl", default=OUT_JSONL)
    ap.add_argument("--no-fix-obj-lb", action="store_true",
                    help="JANGAN tambal lb=0 (reproduksi apa adanya kode ReSocratic)")
    args = ap.parse_args()
    apply_fix = not args.no_fix_obj_lb
    print(f"[gt] perbaikan idiom obj lb=0 -> -inf: "
          f"{'AKTIF (Opsi B)' if apply_fix else 'MATI (apa adanya)'}")

    with open(SRC) as f:
        data = json.load(f)
    if args.limit:
        data = data[:args.limit]
    print(f"[gt] {len(data)} item dari {SRC}")

    # Resume: item yang sudah dihitung di-skip (tahan crash / reboot).
    done = {}
    if os.path.exists(args.out_jsonl):
        with open(args.out_jsonl) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    done[r["i"]] = r
                except (json.JSONDecodeError, KeyError):
                    continue
        print(f"[gt] resume: {len(done)} sudah ada, dilewati")

    todo = [(i, get_code(item), args.timeout, apply_fix)
            for i, item in enumerate(data) if i not in done]
    print(f"[gt] dikerjakan: {len(todo)} dgn {args.workers} worker\n", flush=True)

    t0 = time.time()
    stats = Counter(r["status"] for r in done.values())
    n_new = 0
    with open(args.out_jsonl, "a") as fout, \
            ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(solve_one, t): t[0] for t in todo}
        for fut in as_completed(futures):
            r = fut.result()
            done[r["i"]] = r
            stats[r["status"]] += 1
            n_new += 1
            fout.write(json.dumps(r) + "\n")
            if n_new % 200 == 0:
                fout.flush()
                os.fsync(fout.fileno())
                el = time.time() - t0
                rate = n_new / el
                eta = (len(todo) - n_new) / rate / 60 if rate else 0
                print(f"[gt] {n_new}/{len(todo)}  {rate:.1f} item/dtk  "
                      f"ETA {eta:.0f} mnt  ok={stats['ok']}", flush=True)
        fout.flush()
        os.fsync(fout.fileno())

    wall = time.time() - t0
    n_ok = stats["ok"]
    print(f"\n[gt] SELESAI {n_new} item dlm {wall/60:.1f} mnt "
          f"({n_new/wall:.1f} item/dtk)" if wall else "")
    print(f"[gt] distribusi hasil eksekusi kode referensi:")
    for s, c in stats.most_common():
        print(f"       {s:<12} {c:>6}  {100*c/max(len(done),1):>5.1f}%")
    print(f"[gt] PUNYA KUNCI JAWABAN: {n_ok}/{len(done)} "
          f"({100*n_ok/max(len(done),1):.1f}%)")

    # Tulis dataset + kolom "answer" (hanya kalau full run, bukan --limit)
    if not args.limit:
        for i, item in enumerate(data):
            r = done.get(i)
            item["answer"] = r["answer"] if r else None
        with open(OUT_JSON, "w") as f:
            json.dump(data, f)
        print(f"[gt] -> {OUT_JSON}  (kolom 'answer' ditambahkan)")
        print(f"[gt] Item tanpa kunci ({len(done)-n_ok}) HARUS dibuang dari "
              f"data training RLVR -- tak ada kunci = tak bisa dinilai.")


if __name__ == "__main__":
    main()
