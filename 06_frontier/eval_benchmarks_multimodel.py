"""
Multi-model failure-distribution eval (L0-L5) di 6 benchmark — HF transformers (pgx1/GB10).
Menjawab: apakah dominasi L4 (wrong_value) karakteristik TASK atau artefak 7B?

Reuse penuh infra eval 7B (apple-to-apple): build_prompt (SYSTEM_PROMPT sama),
_extract_ground_truth (dari `results`), SCIPSandbox.run -> status = L0-L5.
Benchmark TAK punya reference formula -> L6 tak terukur; klasifikasi mentok L5 (correct).

Mode:
  dist : Exp1 — subsample N/benchmark (stratified seed), distribusi L0-L5 per benchmark.
  hard : Exp2 — subset 847 hard-failure (dari passk_per_problem.csv), berapa % tetap gagal.

Greedy pass@1 (do_sample=False, k=1), match protokol eval 7B.
Usage:
  .venv-rl/bin/python scripts/eval_benchmarks_multimodel.py \
    --model Qwen/Qwen2.5-32B-Instruct --mode dist --subsample 100 \
    --benchmarks-dir data/benchmarks --out results/multimodel/qwen32b_dist.json
"""
import argparse
import json
import os
import sys
import csv
import random
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import mlflow
# transformers di-impor LAZY di path hf (backend openai/Mac tak butuh transformers)

MLF_TRACKING = os.environ.get("MLFLOW_TRACKING_URI", "http://100.79.44.10:5500")

from or_rlvr.data.dataset import build_prompt
from or_rlvr.evaluation.benchmarks import _extract_ground_truth
from or_rlvr.reward.solver import SCIPSandbox

BENCHMARKS = ["nl4opt", "mamo_easy", "mamo_complex", "industryor", "optibench", "optmath"]
# status SCIP -> level taxonomy (benchmark: L6 tak mungkin, mentok L5)
STATUS_TO_L = {
    "format_error": "L0", "syntax_error": "L1", "exec_error": "L2",
    "infeasible": "L3", "unbounded": "L3", "wrong_value": "L4",
    "correct": "L5", "correct_formula": "L5",
}


def load_raw(bench, bdir):
    """Return list of (pid, question, gt). pid = '{bench}#{index}'."""
    path = os.path.join(bdir, f"{bench}.json")
    data = json.load(open(path))
    if isinstance(data, dict):
        data = data.get("data", list(data.values())[0])
    out = []
    for i, item in enumerate(data):
        q = item.get("question") or item.get("problem") or item.get("nl")
        idx = str(item.get("index", i))
        try:
            gt = _extract_ground_truth(item)
        except Exception:
            continue
        if q is None:
            continue
        out.append((f"{bench}#{idx}", q, gt))
    return out


def gen_and_classify(model, tok, sandbox, items, max_new, device, batch_size=8,
                     mlf=False):
    """BATCHED greedy generation (left-pad) -> throughput ~batch_size x. items:
    list (pid, question, gt). Return list of dicts {pid, bench, level, status}.
    mlf=True -> log progress + running L-dist ke MLflow tiap batch (live visibility)."""
    recs = []
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    import time as _t
    running = Counter()
    N = len(items)
    for i in range(0, len(items), batch_size):
        batch = items[i:i + batch_size]
        prompts = [build_prompt(q) for (_, q, _) in batch]
        inp = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                  max_length=2048).to(device)
        t0 = _t.monotonic()
        with torch.no_grad():
            out = model.generate(**inp, do_sample=False, max_new_tokens=max_new,
                                  pad_token_id=tok.eos_token_id)
        plen = inp["input_ids"].shape[1]
        for j, (pid, q, gt) in enumerate(batch):
            text = tok.decode(out[j][plen:], skip_special_tokens=True)
            res = sandbox.run(text, gt, None)
            lvl = STATUS_TO_L.get(res.status, "L0")
            running[lvl] += 1
            recs.append({"pid": pid, "bench": pid.split("#")[0],
                         "level": lvl, "status": res.status})
        done = min(i + batch_size, len(items))
        print(f"  {done}/{len(items)} done ({_t.monotonic()-t0:.0f}s/batch)", flush=True)
        if mlf:  # progress + running L-dist live ke MLflow
            m = {"problems_done": done, "progress_pct": round(100 * done / N, 1),
                 "sec_per_batch": round(_t.monotonic() - t0, 1)}
            for lvl in ("L0", "L1", "L2", "L3", "L4", "L5"):
                m[f"run_{lvl}_pct"] = round(100 * running.get(lvl, 0) / done, 1)
            mlflow.log_metrics(m, step=done)
    return recs


def build_demo(path="data/resocratic_29k_final.json", idx=0):
    """Satu contoh in-context (untuk 1-shot) dari ReSocratic train — TAK dari benchmark
    (tak bocor). Format persis SYSTEM_PROMPT. Return (question, answer)."""
    d = json.load(open(path))
    it = d[idx]
    ans = ("[REASONING]\n" + (it.get("nl_solution") or "").strip() + "\n[/REASONING]\n"
           "[FORMULA]\n(model dijabarkan dalam kode)\n[/FORMULA]\n[CODE]\n```python\n"
           + (it.get("code_solution") or "").strip() + "\n```\n[/CODE]")
    return it["question"], ans


def gen_and_classify_openai(items, model_name, max_new, sandbox, workers=8, mlf=False,
                            demo=None):
    """Backend OpenAI API (GPT-4o dll) — greedy(temp0) pass@1, CONCURRENT (ThreadPool).
    demo=(q,a) -> 1-shot (contoh sbg giliran user/assistant sebelum soal). Butuh OPENAI_API_KEY."""
    from openai import OpenAI
    from concurrent.futures import ThreadPoolExecutor
    from or_rlvr.data.dataset import SYSTEM_PROMPT
    client = OpenAI()  # baca OPENAI_API_KEY dari env

    def one(item):
        pid, q, gt = item
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        if demo:
            msgs += [{"role": "user", "content": demo[0]},
                     {"role": "assistant", "content": demo[1]}]
        msgs.append({"role": "user", "content": q})
        try:
            r = client.chat.completions.create(
                model=model_name, temperature=0, max_tokens=max_new, messages=msgs)
            text = r.choices[0].message.content or ""
        except Exception as e:
            print(f"  [api-err] {pid}: {e}", flush=True)
            text = ""  # error API -> classify L0 (format_error)
        res = sandbox.run(text, gt, None)
        return {"pid": pid, "bench": pid.split("#")[0],
                "level": STATUS_TO_L.get(res.status, "L0"), "status": res.status}

    recs, running, N = [], Counter(), len(items)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for k, rec in enumerate(ex.map(one, items)):
            recs.append(rec)
            running[rec["level"]] += 1
            if (k + 1) % 20 == 0 or (k + 1) == N:
                print(f"  {k+1}/{N} done", flush=True)
                if mlf:
                    m = {"problems_done": k + 1, "progress_pct": round(100 * (k + 1) / N, 1)}
                    for lvl in ("L0", "L1", "L2", "L3", "L4", "L5"):
                        m[f"run_{lvl}_pct"] = round(100 * running.get(lvl, 0) / (k + 1), 1)
                    mlflow.log_metrics(m, step=k + 1)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", choices=["hf", "openai"], default="hf")
    ap.add_argument("--workers", type=int, default=8, help="openai: concurrency")
    ap.add_argument("--shots", type=int, default=0, help="0=zero-shot, 1=one-shot (contoh in-context)")
    ap.add_argument("--node", default=os.environ.get("GPULAB_NODE", ""),
                    help="nama node (aorus/pgx1/...) -> param MLflow utk link dashboard gpulab")
    ap.add_argument("--adapter", default="", help="hf: path LoRA adapter (base+adapter, mis. checkpoint RL/SFT)")
    ap.add_argument("--label", default="", help="override nama run MLflow (mis. structure-rl-sft)")
    ap.add_argument("--mode", choices=["dist", "hard"], required=True)
    ap.add_argument("--benchmarks-dir", default="data/benchmarks")
    ap.add_argument("--subsample", type=int, default=100, help="dist: N/benchmark")
    ap.add_argument("--hard-csv", default="results/passk/passk_per_problem.csv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=30)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # openai: resolve key (env ATAU ~/.openai_key) SEBELUM start MLflow (cegah run dangling)
    if args.backend == "openai" and not os.environ.get("OPENAI_API_KEY"):
        kf = os.path.expanduser("~/.openai_key")
        if os.path.exists(kf):
            os.environ["OPENAI_API_KEY"] = open(kf).read().strip()
            print(f"[key] dari {kf}", flush=True)
        else:
            sys.exit("ERROR: OPENAI_API_KEY tak diset & ~/.openai_key tak ada.\n"
                     "  Perbaiki: echo 'sk-...' > ~/.openai_key   (lalu jalankan ulang)")

    random.seed(args.seed)
    device = "cuda"

    # --- MLflow: run muncul SAAT START (live), progress per-batch, final di akhir ---
    mlflow.set_tracking_uri(args.tracking_uri if hasattr(args, "tracking_uri") else MLF_TRACKING)
    demo = build_demo() if args.shots > 0 else None
    mlflow.set_experiment("sirl-multimodel")
    _mname = args.label or args.model.split("/")[-1]
    _shot = f"-{args.shots}shot" if args.shots > 0 else ""
    mlflow.start_run(run_name=f"{_mname}{_shot}-{args.mode}")
    _params = {"model": args.model, "mode": args.mode, "max_new": args.max_new,
               "batch_size": args.batch_size, "subsample": args.subsample,
               "seed": args.seed, "shots": args.shots}
    if args.node:
        _params["node"] = args.node   # -> attach ke node-item dashboard gpulab
    mlflow.log_params(_params)

    tok = model = None
    if args.backend == "hf":
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print(f"[load] {args.model} bf16{' + adapter '+args.adapter if args.adapter else ''} ...", flush=True)
        tok = AutoTokenizer.from_pretrained(args.adapter or args.model)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map=device)
        if args.adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, args.adapter)
        model.eval()
    else:
        print(f"[openai] {args.model} via API, workers={args.workers}", flush=True)
    sandbox = SCIPSandbox(timeout=args.timeout)

    # kumpulkan item target
    if args.mode == "dist":
        items = []
        for b in BENCHMARKS:
            raw = load_raw(b, args.benchmarks_dir)
            k = min(args.subsample, len(raw))
            items += random.sample(raw, k)
            print(f"[dist] {b}: {len(raw)} -> sample {k}", flush=True)
    else:
        # hard: 847 pid dari csv, join question+gt via benchmark file (by index)
        want = defaultdict(set)
        for row in csv.DictReader(open(args.hard_csv)):
            want[row["bench"]].add(row["pid"])
        items = []
        for b, pids in want.items():
            m = {pid: (pid, q, gt) for (pid, q, gt) in load_raw(b, args.benchmarks_dir)}
            found = [m[p] for p in pids if p in m]
            items += found
            print(f"[hard] {b}: want {len(pids)}, matched {len(found)}", flush=True)

    print(f"[gen] {len(items)} problems, backend={args.backend}, max_new={args.max_new}, "
          f"greedy pass@1", flush=True)
    if args.backend == "openai":
        recs = gen_and_classify_openai(items, args.model, args.max_new, sandbox,
                                       workers=args.workers, mlf=True, demo=demo)
    else:
        recs = gen_and_classify(model, tok, sandbox, items, args.max_new, device,
                                batch_size=args.batch_size, mlf=True)

    # agregasi
    by_bench = defaultdict(Counter)
    overall = Counter()
    for r in recs:
        by_bench[r["bench"]][r["level"]] += 1
        overall[r["level"]] += 1
    n = len(recs)
    summary = {
        "model": args.model, "mode": args.mode, "shots": args.shots,
        "n": n, "max_new": args.max_new, "seed": args.seed,
        "overall_level_dist": dict(overall),
        "overall_pct": {k: round(100 * v / max(n, 1), 1) for k, v in overall.items()},
        "L4_wrong_value_pct": round(100 * overall.get("L4", 0) / max(n, 1), 1),
        "L5_correct_pct": round(100 * overall.get("L5", 0) / max(n, 1), 1),
        "by_benchmark": {b: dict(c) for b, c in by_bench.items()},
    }
    if args.mode == "hard":
        still_fail = sum(overall.get(l, 0) for l in ("L0", "L1", "L2", "L3", "L4"))
        summary["hard_still_fail_pct"] = round(100 * still_fail / max(n, 1), 1)
        summary["hard_recovered_L5_pct"] = round(100 * overall.get("L5", 0) / max(n, 1), 1)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"summary": summary, "records": recs}, open(args.out, "w"), indent=1)

    # --- MLflow: metrik FINAL (distribusi L0-L5 + L4/L5 + per-benchmark) + artifact ---
    for lvl, pct in summary["overall_pct"].items():
        mlflow.log_metric(f"pct_{lvl}", pct)
    mlflow.log_metric("L4_wrong_value_pct", summary["L4_wrong_value_pct"])
    mlflow.log_metric("L5_correct_pct", summary["L5_correct_pct"])
    if args.mode == "hard":
        mlflow.log_metric("hard_still_fail_pct", summary.get("hard_still_fail_pct", 0))
        mlflow.log_metric("hard_recovered_L5_pct", summary.get("hard_recovered_L5_pct", 0))
    for b, c in summary["by_benchmark"].items():
        tot = sum(c.values()) or 1
        mlflow.log_metric(f"{b}_L4_pct", round(100 * c.get("L4", 0) / tot, 1))
        mlflow.log_metric(f"{b}_L5_pct", round(100 * c.get("L5", 0) / tot, 1))
    mlflow.log_artifact(args.out)
    mlflow.end_run()

    print("=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=1), flush=True)
    print(f"[saved] {args.out} + MLflow sirl-multimodel", flush=True)


if __name__ == "__main__":
    main()
