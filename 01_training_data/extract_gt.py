"""
Ekstraksi ground-truth (GT) untuk ReSocratic-29k.

ReSocratic TIDAK punya field `answer`, tapi punya `code_solution` (kode pyscipopt
referensi yang bisa dijalankan). GT = nilai objektif hasil menjalankan kode itu
lewat SCIPSandbox -> getObjVal().

Tahan-crash: tiap item yang selesai ditulis ke cache JSONL (resume saat restart).
Paralel: ThreadPoolExecutor; kerja berat ada di subprocess SCIP (sandbox sudah
mengisolasi tiap solve di subprocess sendiri), jadi thread cukup untuk konkurensi
dan segfault SCIP tertahan di subprocess (-> dihitung gagal, tidak membunuh run).

Output:
  data/.cache_gt.jsonl          cache per-item (boleh dihapus setelah selesai)
  data/resocratic_29k_gt.json   item yang punya GT valid (+ field "answer")
"""
import os
import sys
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from orlib.reward.solver import SCIPSandbox

DATA_PATH = "data/resocratic_29k.json"
CACHE_PATH = "data/.cache_gt.jsonl"
OUT_PATH = "data/resocratic_29k_gt.json"
N_WORKERS = 12
TIMEOUT = 20

sandbox = SCIPSandbox(timeout=TIMEOUT)


def solve_one(i: int, code: str) -> dict:
    """Jalankan code_solution referensi, kembalikan status + objval."""
    try:
        res = sandbox._execute_with_timeout(code)
    except Exception as e:  # pengaman; sandbox sudah menelan sebagian besar error
        return {"i": i, "status": "exec_fail", "objval": None, "err": str(e)[:80]}
    if res is None:
        return {"i": i, "status": "exec_fail", "objval": None}
    st = (res.get("status") or "unknown").lower()
    objval = res.get("objval")
    if st == "optimal" and objval is not None:
        return {"i": i, "status": "optimal", "objval": float(objval)}
    return {"i": i, "status": st, "objval": None}


def load_done(path: str) -> dict:
    done = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    done[rec["i"]] = rec
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def main():
    data = json.load(open(DATA_PATH))
    n = len(data)
    done = load_done(CACHE_PATH)
    print(f"Total item: {n} | sudah di cache: {len(done)}", flush=True)

    todo = [i for i in range(n) if i not in done]
    if not todo:
        print("Semua item sudah diproses; rakit output final.", flush=True)
    else:
        print(f"Memproses {len(todo)} item dengan {N_WORKERS} worker...", flush=True)
        lock = threading.Lock()
        cache_f = open(CACHE_PATH, "a")
        counter = [0]
        try:
            with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
                futs = {ex.submit(solve_one, i, data[i]["code_solution"]): i
                        for i in todo}
                for fut in as_completed(futs):
                    rec = fut.result()
                    with lock:
                        cache_f.write(json.dumps(rec) + "\n")
                        cache_f.flush()
                        counter[0] += 1
                        if counter[0] % 100 == 0:
                            os.fsync(cache_f.fileno())
                            print(f"  {counter[0]}/{len(todo)} selesai", flush=True)
        finally:
            cache_f.flush()
            os.fsync(cache_f.fileno())
            cache_f.close()
        done = load_done(CACHE_PATH)

    # Rakit output final + statistik
    stats = {"optimal": 0, "zero": 0, "exec_fail": 0, "other": 0}
    out = []
    for i in range(n):
        rec = done.get(i)
        if rec is None:
            stats["exec_fail"] += 1
            continue
        if rec["status"] == "optimal":
            stats["optimal"] += 1
            if abs(rec["objval"]) < 1e-9:
                stats["zero"] += 1
            item = dict(data[i])
            item["answer"] = rec["objval"]
            out.append(item)
        elif rec["status"] == "exec_fail":
            stats["exec_fail"] += 1
        else:
            stats["other"] += 1

    json.dump(out, open(OUT_PATH, "w"))
    print("=" * 50, flush=True)
    print(f"GT valid (optimal)   : {stats['optimal']} ({100*stats['optimal']/n:.1f}%)"
          f"  [di antaranya objval=0: {stats['zero']}]", flush=True)
    print(f"infeasible/unbounded : {stats['other']}", flush=True)
    print(f"gagal solve (dibuang): {stats['exec_fail']}", flush=True)
    print(f"-> {len(out)} item RLVR-ready ditulis ke {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
