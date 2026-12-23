"""
Diagnosa LENGKAP kode yang dihasilkan model: kenapa eval_loss kecil tapi banyak
salah saat kode dijalankan.

Regenerasi SEMUA sampel GAGAL (status != correct/correct_formula) di kedua
benchmark (greedy => deterministik, identik dgn saat eval), jalankan kodenya
sambil MENANGKAP stderr/timeout (sandbox asli membuangnya), lalu simpan record
penuh ke cache JSONL agar tahan-crash & bisa dianalisis tanpa muat model lagi.

Output: results/diag_codegen.jsonl  (1 baris/sampel gagal)
  {bench,i,gt,status,model_obj,rel_err,exec_kind,exc_type,exc_last,code}
"""
import os
import sys
import json
import yaml
import uuid
import tempfile
import subprocess
import traceback

import torch

from orlib.evaluation.evaluator import Evaluator
from orlib.evaluation.benchmarks import load_benchmark
from orlib.reward.solver import SCIPSandbox, SCIP_TEMPLATE

BENCHES = [
    ("optibench", "data/benchmarks/optibench.json",
     "results/.cache__checkpoints__sft__final__optibench.jsonl"),
    ("nl4opt", "data/benchmarks/nl4opt.json",
     "results/.cache__checkpoints__sft__final__nl4opt.jsonl"),
]
CKPT = "checkpoints/sft/final"
OUT = "results/diag_codegen.jsonl"
TIMEOUT = 20
GOOD = ("correct", "correct_formula")


def failing_indices(cache_path):
    out = []
    with open(cache_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r["status"] not in GOOD:
                out.append(r["i"])
    return out


def run_capture(code):
    """Jalankan kode lewat SCIP_TEMPLATE, tangkap stderr/timeout/objval."""
    run_id = uuid.uuid4().hex
    lp_path = os.path.join(tempfile.gettempdir(), f"diag_{run_id}.lp")
    script = SCIP_TEMPLATE.format(code=code, lp_path=lp_path)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(script)
            tmp = f.name
        proc = subprocess.run([sys.executable, tmp], capture_output=True,
                              text=True, timeout=TIMEOUT)
        objval = None
        scip_status = None
        for line in proc.stdout.split("\n"):
            if line.startswith("SCIP_RESULT:"):
                d = json.loads(line[len("SCIP_RESULT:"):])
                objval = d.get("objval")
                scip_status = d.get("status")
                break
        stderr = proc.stderr.strip()
        if objval is not None or scip_status is not None:
            return {"exec_kind": "ran", "scip_status": scip_status,
                    "objval": objval, "exc_type": None, "exc_last": None}
        # tidak ada SCIP_RESULT => crash sebelum optimize / exception
        exc_type, exc_last = None, None
        if stderr:
            lines = [l for l in stderr.split("\n") if l.strip()]
            exc_last = lines[-1][:200] if lines else None
            # cari baris "XxxError:" terakhir
            for l in reversed(lines):
                if ":" in l and l.split(":")[0].strip().endswith(("Error", "Exception")):
                    exc_type = l.split(":")[0].strip()
                    exc_last = l[:200]
                    break
            if exc_type is None and exc_last:
                # mis. "SCIP_ERROR:..." atau segfault tanpa python traceback
                exc_type = exc_last.split(":")[0][:60]
        return {"exec_kind": "exception", "scip_status": None, "objval": None,
                "exc_type": exc_type, "exc_last": exc_last}
    except subprocess.TimeoutExpired:
        return {"exec_kind": "timeout", "scip_status": None, "objval": None,
                "exc_type": "TIMEOUT", "exc_last": f">{TIMEOUT}s"}
    except Exception as e:
        return {"exec_kind": "harness_fail", "scip_status": None, "objval": None,
                "exc_type": type(e).__name__, "exc_last": str(e)[:200]}
    finally:
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)
        if os.path.exists(lp_path):
            os.unlink(lp_path)


def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    done.add((r["bench"], r["i"]))
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    sandbox = SCIPSandbox(timeout=TIMEOUT)
    done = load_done(OUT)

    # daftar tugas (bench,i) yang belum dikerjakan
    tasks = []
    bench_samples = {}
    for name, path, cache in BENCHES:
        samples = load_benchmark(name, path)
        bench_samples[name] = samples
        for i in failing_indices(cache):
            if (name, i) not in done:
                tasks.append((name, i))
    print(f"Total sampel gagal belum didiagnosa: {len(tasks)} "
          f"(sudah ada: {len(done)})", flush=True)
    if not tasks:
        print("Semua sudah didiagnosa.", flush=True)
        return

    ev = Evaluator(cfg)
    model, tok = ev._load_model(CKPT)

    out_f = open(OUT, "a")
    try:
        for n, (name, i) in enumerate(tasks, 1):
            s = bench_samples[name][i]
            gen = ev._generate(model, tok, s.question)
            code = sandbox.extract_code_block(gen)
            res = sandbox.run(gen, ground_truth=s.ground_truth,
                              reference_formula=s.reference_formula)
            ex = run_capture(code) if code else {
                "exec_kind": "no_code", "scip_status": None, "objval": None,
                "exc_type": "NO_CODE_BLOCK", "exc_last": None}
            rel_err = None
            if ex["objval"] is not None and s.ground_truth is not None:
                denom = max(abs(s.ground_truth), 1.0)
                rel_err = abs(ex["objval"] - s.ground_truth) / denom
            rec = {
                "bench": name, "i": i, "gt": s.ground_truth,
                "status": res.status,
                "model_obj": ex["objval"], "rel_err": rel_err,
                "scip_status": ex["scip_status"],
                "exec_kind": ex["exec_kind"], "exc_type": ex["exc_type"],
                "exc_last": ex["exc_last"],
                "code": (code or "")[:4000],
            }
            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()
            os.fsync(out_f.fileno())
            if n % 10 == 0:
                print(f"  {n}/{len(tasks)} ...", flush=True)
    finally:
        out_f.close()
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print("[selesai diagnosa]", flush=True)


if __name__ == "__main__":
    main()
