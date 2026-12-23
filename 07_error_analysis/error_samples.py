"""
Regenerate one representative example per error category and capture:
  problem -> model's generated code -> predicted objective value -> correct GT value.
Reuses the exact Evaluator/SCIPSandbox machinery so status reproduces identically.
"""
import os, sys, json, yaml
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orlib.evaluation.evaluator import Evaluator
from orlib.evaluation.benchmarks import load_benchmark

# (status, benchmark, index) chosen from the SFT-baseline caches
PICKS = [
    ("format_error", "mamo_complex", 41),
    ("syntax_error", "optibench", 38),
    ("exec_error",   "mamo_complex", 17),
    ("infeasible",   "mamo_complex", 21),
    ("unbounded",    "nl4opt", 175),
    ("wrong_value",  "mamo_complex", 0),
    ("correct",      "mamo_complex", 1),
]

cfg = yaml.safe_load(open("config.yaml"))
paths = {b["name"]: b["path"] for b in cfg["evaluation"]["benchmarks"]}

ev = Evaluator(cfg)
model, tok = ev._load_model("checkpoints/sft/final")

# cache loaded benchmarks
loaded = {}
def get_sample(bm, i):
    if bm not in loaded:
        loaded[bm] = load_benchmark(bm, paths[bm])
    return loaded[bm][i]

out = []
for status, bm, i in PICKS:
    s = get_sample(bm, i)
    gen = ev._generate(model, tok, s.question)
    res = ev.sandbox.run(gen, ground_truth=s.ground_truth,
                         reference_formula=s.reference_formula)
    rec = {
        "expected_status": status,
        "benchmark": bm, "index": i,
        "question": s.question,
        "ground_truth": s.ground_truth,
        "reproduced_status": res.status,
        "predicted_value": res.objective_value,
        "error_message": getattr(res, "error_message", None),
        "generated": gen,
    }
    out.append(rec)
    print(f"[{status:<13}] {bm}#{i} -> repro={res.status} pred={res.objective_value} gt={s.ground_truth}",
          flush=True)

with open("results/error_samples.json", "w") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print("WROTE results/error_samples.json")
