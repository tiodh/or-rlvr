"""
Analisis data ReSocratic-29k sebelum SFT ulang.

Kenapa: build_ground_truth.py menemukan 5.157/29.164 (17,7%) kode referensi
ReSocratic RUSAK (infeasible/unbounded/gagal jalan). SFT lama dilatih pada
SELURUH 29k -- artinya model meniru 5.157 contoh yang salah. Sebelum SFT ulang
kita perlu tahu: yang mana rusak, KENAPA rusak, dan apakah kerusakannya bias ke
jenis/kesulitan soal tertentu (kalau ya, membuangnya menggeser distribusi training).

Menghasilkan:
  - silang rusak x `type` (jenis soal) dan x `var_num` (proksi kesulitan)
  - akar sebab exec_fail: pesan error Python/SCIP yang sebenarnya (build_ground_truth
    hanya mencatat status, bukan sebabnya -> di sini kode dijalankan ulang dgn stderr)
  - sebaran nilai jawaban (deteksi kunci yang tak masuk akal, mis. 0 atau ekstrem)

Pakai: .venv/bin/python 01_training_data/analyze_dataset.py [--n-exec-fail 150]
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
from orlib.reward.solver import SCIP_TEMPLATE  # noqa: E402


def bucket_vars(v):
    if v is None:
        return "?"
    for lo, hi in [(0, 5), (6, 10), (11, 20), (21, 50)]:
        if lo <= v <= hi:
            return f"{lo}-{hi}"
    return "50+"


def real_error(args):
    """Jalankan kode referensi & tangkap pesan error SEBENARNYA (bukan cuma status)."""
    i, code = args
    lp = os.path.join(tempfile.gettempdir(), f"an_{i}.lp")
    script = SCIP_TEMPLATE.format(code=code, lp_path=lp)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(script)
            tmp = f.name
        p = subprocess.run([sys.executable, tmp], capture_output=True,
                           text=True, timeout=30)
        err = (p.stderr or "").strip()
        if not err:
            return i, "TIMEOUT/NO_OUTPUT", ""
        lines = [l for l in err.split("\n") if l.strip()]
        last = lines[-1]
        kind = last.split(":")[0].strip()[:40]
        return i, kind, last[:160]
    except subprocess.TimeoutExpired:
        return i, "Timeout", "melebihi 30 dtk"
    except Exception as e:
        return i, type(e).__name__, str(e)[:160]
    finally:
        for pth in (tmp, lp):
            if pth and os.path.exists(pth):
                os.unlink(pth)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-exec-fail", type=int, default=150,
                    help="berapa item exec_fail dijalankan ulang utk cari akar sebab")
    args = ap.parse_args()

    data = json.load(open("data/resocratic_29k.json"))
    gt = {}
    with open("data/resocratic_29k_gt.jsonl") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                gt[r["i"]] = r

    OK = "ok"
    rows = []
    for i, it in enumerate(data):
        g = gt.get(i, {})
        rows.append({
            "i": i, "status": g.get("status", "?"), "answer": g.get("answer"),
            "type": it.get("type", "?"), "var_num": it.get("var_num"),
        })

    n = len(rows)
    n_ok = sum(1 for r in rows if r["status"] == OK)
    print("=" * 74)
    print(f"ReSocratic-29k: {n} item | punya kunci {n_ok} ({100*n_ok/n:.1f}%) | "
          f"RUSAK {n-n_ok} ({100*(n-n_ok)/n:.1f}%)")
    print("=" * 74)

    print("\n--- RUSAK per JENIS SOAL (`type`) ---")
    by_t = defaultdict(Counter)
    for r in rows:
        by_t[r["type"]][r["status"]] += 1
    print(f"{'type':<22}{'n':>7}{'ok':>7}{'%ok':>8}{'infeas':>8}{'unbnd':>8}{'fail':>7}")
    for t, c in sorted(by_t.items(), key=lambda x: -sum(x[1].values())):
        tot = sum(c.values())
        print(f"{str(t):<22}{tot:>7}{c[OK]:>7}{100*c[OK]/tot:>7.1f}%"
              f"{c['infeasible']:>8}{c['unbounded']:>8}{c['exec_fail']:>7}")

    print("\n--- RUSAK per KESULITAN (`var_num` = jumlah variabel) ---")
    by_v = defaultdict(Counter)
    for r in rows:
        by_v[bucket_vars(r["var_num"])][r["status"]] += 1
    print(f"{'var_num':<22}{'n':>7}{'ok':>7}{'%ok':>8}")
    order = ["0-5", "6-10", "11-20", "21-50", "50+", "?"]
    for b in [x for x in order if x in by_v]:
        c = by_v[b]
        tot = sum(c.values())
        print(f"{b:<22}{tot:>7}{c[OK]:>7}{100*c[OK]/tot:>7.1f}%")

    fails = [r["i"] for r in rows if r["status"] == "exec_fail"]
    print(f"\n--- AKAR SEBAB exec_fail (menjalankan ulang {min(args.n_exec_fail, len(fails))}"
          f" dari {len(fails)}, menangkap stderr) ---")
    sample = fails[:args.n_exec_fail]
    kinds, examples = Counter(), {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for i, kind, msg in ex.map(real_error,
                                   [(i, get_code(data[i])) for i in sample]):
            kinds[kind] += 1
            examples.setdefault(kind, (i, msg))
    for k, c in kinds.most_common():
        i, msg = examples[k]
        print(f"  {c:>4}x  {k}")
        print(f"          contoh (item {i}): {msg}")

    ans = [r["answer"] for r in rows if r["answer"] is not None]
    zeros = sum(1 for a in ans if a == 0.0)
    print(f"\n--- SEBARAN KUNCI JAWABAN ({len(ans)} nilai) ---")
    s = sorted(ans)
    print(f"  min {s[0]:.4g} | p25 {s[len(s)//4]:.4g} | median {s[len(s)//2]:.4g} "
          f"| p75 {s[3*len(s)//4]:.4g} | max {s[-1]:.4g}")
    print(f"  jawaban == 0.0 : {zeros} ({100*zeros/len(ans):.1f}%) "
          f"<- curigai: model bisa 'benar' dgn membuang semua constraint")
    print(f"  jawaban negatif: {sum(1 for a in ans if a < 0)}")


if __name__ == "__main__":
    main()
