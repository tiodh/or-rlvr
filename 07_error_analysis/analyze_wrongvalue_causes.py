"""
Membongkar PENYEBAB wrong_value menjadi kategori terukur.

wrong_value = kode jalan, angka salah. Tapi "salah" itu bukan satu hal. Skrip ini
menyelesaikan ulang kode model, membaca objektif & nilai variabelnya, lalu
mengklasifikasikan tiap kasus ke SEBAB yang paling mungkin:

  1. ARAH SALAH        : arah objektif model bertentangan dgn tujuan soal.
                         -> pasti salah model (fatal).
  2. TERLALU LONGGAR    : objektif model LEBIH BAIK dari kunci (min: lebih rendah;
                         maks: lebih tinggi). Ruang solusi terlalu bebas.
                         -> constraint HILANG di model, ATAU kunci over-constrained/keliru.
  3. TERLALU KETAT      : objektif model LEBIH BURUK dari kunci.
                         -> model over-constrained / objektif salah / koefisien salah.
  4. TIPE SALAH         : semua variabel CONTINUOUS padahal kunci bilangan bulat.
                         (bisa tumpang tindih dgn 2/3; dilaporkan terpisah)

CATATAN JUJUR: tanpa kode referensi benchmark, kategori 2 tak bisa dipisah sempurna
antara "model buang constraint" vs "kunci benchmark keliru" (lihat MAMO-Easy#149).
Karena itu kategori 2 dilaporkan apa adanya + estimasi berapa yang solusinya
"mencurigakan bagus".

Output: logs/wrongvalue_causes.json
Pakai : .venv/bin/python 07_error_analysis/analyze_wrongvalue_causes.py
"""
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.analyze_components import extract_code, structure  # noqa: E402
from scripts.analyze_factors import want_direction  # noqa: E402
from orlib.evaluation.benchmarks import load_benchmark  # noqa: E402

BENCH = ["optibench", "nl4opt", "mamo_easy", "mamo_complex", "industryor", "optmath"]
CACHE = "results/.cache__checkpoints__rlvr_instruct_graded__final__vllm__{}.jsonl"
GEN = "results/vllm/rlvr_graded_8k/{}.jsonl"
REL = 1e-6

SOLVE = '''
import pyscipopt, json
from pyscipopt import Model, quicksum
{code}
try:
    st = model.getStatus()
    print("R:" + json.dumps({{"status": st,
        "obj": model.getObjVal() if st=="optimal" else None}}))
except Exception as e:
    print("R:" + json.dumps({{"status":"err","obj":None}}))
'''


def solve(code, timeout=20):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(SOLVE.format(code=code)); t = f.name
    try:
        p = subprocess.run([sys.executable, t], capture_output=True, text=True, timeout=timeout)
        for ln in p.stdout.split("\n"):
            if ln.startswith("R:"):
                return json.loads(ln[2:])
    except Exception:
        return None
    finally:
        os.unlink(t)
    return None


def classify(item, code_text):
    q = item.question if hasattr(item, "question") else item["question"]
    gt = item.ground_truth if hasattr(item, "ground_truth") else item["answer"]
    code = extract_code(code_text)
    st = structure(code)
    if st is None or gt is None:
        return None
    want = want_direction(q)
    got = st["sense"]
    types = set(st["vtypes"].keys())
    is_cont = bool(types) and not (types & {"INTEGER", "BINARY", "I", "B"})
    gt_integer = abs(gt - round(gt)) < 1e-6

    # arah salah -> langsung
    if want and got and want != got:
        return "1. arah objektif salah", is_cont and gt_integer

    res = solve(code)
    if not res or res.get("obj") is None:
        return "0. tak terukur (re-solve gagal)", is_cont and gt_integer
    obj = res["obj"]
    if abs(obj - gt) / max(abs(gt), 1.0) < REL:
        return "0. sebenarnya cocok (re-solve beda)", is_cont and gt_integer

    sense = got or want
    if sense == "minimize":
        better = obj < gt
    elif sense == "maximize":
        better = obj > gt
    else:
        return "0. arah tak diketahui", is_cont and gt_integer

    cause = "2. terlalu longgar (constraint hilang / kunci keliru)" if better \
        else "3. terlalu ketat (over-constraint / objektif salah)"
    return cause, (is_cont and gt_integer)


def main():
    tasks = []
    for b in BENCH:
        samples = load_benchmark(b, f"data/benchmarks/{b}.json")
        status = {json.loads(l)["i"]: json.loads(l)["status"]
                  for l in open(CACHE.format(b)) if l.strip()}
        raw = [json.loads(l) for l in open(GEN.format(b)) if l.strip()][1:]
        for i in [k for k, s in status.items() if s == "wrong_value"]:
            if i < len(raw):
                tasks.append((b, i, samples[i], raw[i].get("text", "")))

    print(f"{len(tasks)} kasus wrong_value dibongkar...\n", flush=True)
    causes = Counter()
    type_flag = 0
    detail = defaultdict(list)

    def work(t):
        b, i, item, txt = t
        r = classify(item, txt)
        return b, i, r

    with ThreadPoolExecutor(max_workers=8) as ex:
        for b, i, r in ex.map(work, tasks):
            if r is None:
                causes["0. tak terklasifikasi"] += 1; continue
            cause, tflag = r
            causes[cause] += 1
            if tflag:
                type_flag += 1
            detail[cause].append(f"{b}#{i}")

    n = len(tasks)
    print("=" * 72)
    print(f"PENYEBAB WRONG_VALUE ({n} kasus)")
    print("=" * 72)
    for k, v in sorted(causes.items()):
        print(f"  {k:<48}{v:>6}  {100*v/n:>5.1f}%")
    print(f"\n  (silang) di antaranya TIPE variabel salah "
          f"(continuous, kunci bulat): {type_flag} ({100*type_flag/n:.1f}%)")

    json.dump({"n": n, "causes": dict(causes), "type_flag": type_flag,
               "detail": {k: v[:20] for k, v in detail.items()}},
              open("logs/wrongvalue_causes.json", "w"), indent=1)
    print("\n-> logs/wrongvalue_causes.json")


if __name__ == "__main__":
    main()
