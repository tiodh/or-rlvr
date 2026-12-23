"""
Generator data latih SINTETIS untuk kelas JOB-SHOP / makespan.

KENAPA kelas ini: analisis menemukan job-shop = 0% di data latih ReSocratic dan
0% akurasi di OptMATH. Kegagalan spesifik: model menulis `max()` Python atas
variabel keputusan (crash) alih-alih LINEARISASI MIN-MAX. Kelas ini harus MASUK
ke data latih -- RL tak bisa menciptakannya dari nol.

FIREWALL BENCHMARK (supaya benchmark tetap sah):
  - Instance dibangun PARAMETRIK dari nol (angka & entitas acak), BUKAN diambil
    dari benchmark. Tak ada satu pun soal OptMATH yang disalin/diparafrase.
  - Kunci jawaban = hasil SCIP atas kode yang KITA tulis benar -> ground truth
    dibangun, bukan dicontek.
  - Tiap item wajib lolos filter kualitas yang SAMA dgn audit data latih:
    feasible, bounded, tidak degenerat.
  - Cek kemiripan terhadap benchmark dilakukan terpisah (scripts/augment/firewall.py).

Yang dihasilkan tiap item:
  question      : soal bahasa alami (prompt)
  code_solution : kode pyscipopt BENAR (min-max dilinearkan dgn benar)
  answer        : makespan optimal (dari SCIP)
  var_num, type, meta

CATATAN PAKAR OR: template formulasi di bawah adalah titik yang perlu divalidasi
pakar -- apakah rumusan disjunctive (urutan operasi di mesin) sudah benar.

Pakai: .venv/bin/python scripts/augment/gen_jobshop.py --n 200 --seed 1
"""
import argparse
import json
import os
import random
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

FIRMS = ["a metal workshop", "a furniture factory", "a print shop", "an electronics plant",
         "a bakery's production line", "a car repair garage", "a textile mill"]
JOBS = ["Order", "Batch", "Job", "Product", "Task"]


def make_instance(rng):
    n_jobs = rng.randint(2, 4)
    n_mach = rng.randint(2, 3)
    # tiap job = urutan operasi pada mesin (permutasi sebagian), tiap operasi punya durasi
    jobs = []
    for _ in range(n_jobs):
        seq = rng.sample(range(n_mach), rng.randint(2, n_mach))
        ops = [(m, rng.randint(2, 9)) for m in seq]
        jobs.append(ops)
    return n_jobs, n_mach, jobs


def to_prompt(n_jobs, n_mach, jobs, firm):
    lines = [f"In {firm}, {n_jobs} jobs must be processed on {n_mach} machines. "
             f"Each job consists of a sequence of operations that must be done in order, "
             f"and each operation runs on a specific machine for a given time. "
             f"A machine can process only one operation at a time. "
             f"Schedule all operations to minimize the makespan (the time the last "
             f"operation finishes)."]
    lines.append("")
    for j, ops in enumerate(jobs):
        parts = [f"operation {k+1} on machine M{m} takes {d} hours" for k, (m, d) in enumerate(ops)]
        lines.append(f"- {JOBS[0]} {j}: " + "; ".join(parts) + ".")
    return "\n".join(lines)


def to_code(n_jobs, n_mach, jobs):
    """Kode pyscipopt BENAR: start-time var per operasi, precedence dalam job,
    disjunctive antar operasi di mesin yang sama (big-M), makespan via MIN-MAX linear."""
    L = []
    L.append("import pyscipopt")
    L.append("from pyscipopt import Model, quicksum")
    L.append("model = Model()")
    # variabel start tiap operasi
    L.append("# start[j,k] = waktu mulai operasi k dari job j")
    starts = {}
    horizon = sum(d for ops in jobs for _, d in ops)
    for j, ops in enumerate(jobs):
        for k, (m, d) in enumerate(ops):
            v = f"s_{j}_{k}"
            starts[(j, k)] = (v, m, d)
            L.append(f'{v} = model.addVar(vtype="CONTINUOUS", name="{v}", lb=0, ub={horizon})')
    # makespan: penampung objektif BEBAS (lb=-inf tak perlu; makespan >=0), TANPA idiom lb=0 keliru
    L.append('makespan = model.addVar(vtype="CONTINUOUS", name="makespan", lb=0, ub=%d)' % horizon)
    L.append('model.setObjective(makespan, "minimize")')
    L.append("# LINEARISASI MIN-MAX: makespan >= akhir SETIAP operasi terakhir tiap job")
    for j, ops in enumerate(jobs):
        k = len(ops) - 1
        v, m, d = starts[(j, k)]
        L.append(f"model.addCons(makespan >= {v} + {d})")
    L.append("# PRECEDENCE: operasi k+1 mulai setelah operasi k selesai (dalam job)")
    for j, ops in enumerate(jobs):
        for k in range(len(ops) - 1):
            v1, _, d1 = starts[(j, k)]
            v2, _, _ = starts[(j, k + 1)]
            L.append(f"model.addCons({v2} >= {v1} + {d1})")
    L.append("# DISJUNCTIVE: dua operasi di mesin sama tak boleh tumpang tindih (big-M)")
    L.append(f"M = {horizon}")
    by_mach = {}
    for (j, k), (v, m, d) in starts.items():
        by_mach.setdefault(m, []).append((j, k, v, d))
    ycnt = 0
    for m, lst in by_mach.items():
        for a in range(len(lst)):
            for b in range(a + 1, len(lst)):
                j1, k1, v1, d1 = lst[a]
                j2, k2, v2, d2 = lst[b]
                y = f"y_{m}_{j1}{k1}_{j2}{k2}"
                ycnt += 1
                L.append(f'{y} = model.addVar(vtype="BINARY", name="{y}")')
                L.append(f"model.addCons({v1} + {d1} <= {v2} + M*(1-{y}))")
                L.append(f"model.addCons({v2} + {d2} <= {v1} + M*{y})")
    L.append("model.optimize()")
    L.append('print("MAKESPAN:", model.getObjVal() if model.getStatus()=="optimal" else None)')
    return "\n".join(L), len(starts) + 1 + ycnt


def solve(code, timeout=30):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
        tmp = f.name
    try:
        p = subprocess.run([sys.executable, tmp], capture_output=True, text=True, timeout=timeout)
        for ln in p.stdout.split("\n"):
            if ln.startswith("MAKESPAN:"):
                val = ln.split(":", 1)[1].strip()
                return None if val == "None" else float(val)
        return None
    except subprocess.TimeoutExpired:
        return "timeout"
    finally:
        os.unlink(tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="data/augment/jobshop.jsonl")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    kept, tries, drop = [], 0, {"none": 0, "timeout": 0, "degenerate": 0, "trivial": 0}
    while len(kept) < args.n and tries < args.n * 6:
        tries += 1
        n_jobs, n_mach, jobs = make_instance(rng)
        code, nvar = to_code(n_jobs, n_mach, jobs)
        ans = solve(code)
        if ans is None:
            drop["none"] += 1; continue
        if ans == "timeout":
            drop["timeout"] += 1; continue
        # FILTER kualitas (sama semangat dgn audit data latih)
        if ans <= 0:
            drop["degenerate"] += 1; continue
        # makespan minimal = operasi terpanjang; kalau makespan == itu, tak ada konflik -> trivial
        longest_job = max(sum(d for _, d in ops) for ops in jobs)
        firm = rng.choice(FIRMS)
        kept.append({
            "question": to_prompt(n_jobs, n_mach, jobs, firm),
            "code_solution": code,
            "answer": ans,
            "var_num": nvar,
            "type": "linear-notable",   # MILP linear (disjunctive big-M)
            "or_class": "job-shop",
            "meta": {"n_jobs": n_jobs, "n_mach": n_mach,
                     "nontrivial": ans > longest_job},
        })

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        for it in kept:
            f.write(json.dumps(it) + "\n")

    nt = sum(1 for it in kept if it["meta"]["nontrivial"])
    print(f"dihasilkan {len(kept)} item job-shop terverifikasi (dari {tries} percobaan)")
    print(f"  dibuang: {drop}")
    print(f"  nontrivial (ada konflik mesin): {nt}/{len(kept)}")
    print(f"  makespan: min={min(it['answer'] for it in kept):.0f} "
          f"max={max(it['answer'] for it in kept):.0f}")
    print(f"  var/soal: {min(it['var_num'] for it in kept)}-{max(it['var_num'] for it in kept)}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
