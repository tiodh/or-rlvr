"""
pass@k FASE-1 (GENERATE) — RLVR R0 di 847 always-wrong. GPU (.venv-vllm).

n=50 sampel/soal, temperature 0,8, top_p 0,95, @8192. Reuse setup VLLMEngine
(loading base+LoRA) tapi pakai SamplingParams n-sampel (bukan greedy default).

RESUMABLE: tiap soal -> file results/passk/gen/{bench}__{i}.jsonl (meta + 50 baris).
Restart melewati soal yang file-nya sudah lengkap (50 sampel). Diproses per-chunk
supaya crash (GPU fault) hanya kehilangan chunk berjalan.

Skoring TIDAK di sini (pyscipopt tak ada di .venv-vllm) -> lihat passk_score.py.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import yaml

from or_rlvr.inference.vllm_engine import VLLMEngine
from or_rlvr.data.dataset import build_prompt
from or_rlvr.evaluation.benchmarks import load_benchmark

CFG = "config_instruct.yaml"
CKPT = "checkpoints/rlvr_instruct_graded/final"   # RLVR R0 (adapter LoRA)
N, TEMP, TOP_P = 50, 0.8, 0.95
CHUNK = 25
OUT = "results/passk/gen"
BENCH = ["optibench", "nl4opt", "mamo_easy", "mamo_complex", "industryor", "optmath"]
RES = {
    "r0": "results/checkpoints__rlvr_instruct_graded__final__vllm.json",
    "r1": "results/checkpoints__rlvr_ablation_r1__final__vllm.json",
    "r2": "results/checkpoints__rlvr_ablation_r2__final__vllm.json",
}


def always_wrong():
    def load(f):
        d = json.load(open(f))
        return {(b, it["i"]): bool(it["correct"])
                for b, bb in d["benchmarks"].items() for it in bb["details"]}
    r0, r1, r2 = load(RES["r0"]), load(RES["r1"]), load(RES["r2"])
    return [k for k in r0 if not r0[k] and not r1.get(k, True) and not r2.get(k, True)]


def done(pid):
    f = os.path.join(OUT, f"{pid[0]}__{pid[1]}.jsonl")
    if not os.path.exists(f):
        return False
    n = sum(1 for _ in open(f)) - 1   # minus meta
    return n >= N


def main():
    os.makedirs(OUT, exist_ok=True)
    aw = always_wrong()
    print(f"always-wrong: {len(aw)}", flush=True)

    # kumpulkan (pid, question, gt) per benchmark
    qmap = {}
    for b in BENCH:
        samples = load_benchmark(b, f"data/benchmarks/{b}.json")
        for j, it in enumerate(samples):
            q = it.question if hasattr(it, "question") else it["question"]
            gt = it.ground_truth if hasattr(it, "ground_truth") else it["answer"]
            qmap[(b, j)] = (q, gt)

    todo = [pid for pid in aw if not done(pid)]
    print(f"belum selesai: {len(todo)} / {len(aw)}", flush=True)
    if not todo:
        print("SEMUA sudah tergenerate.", flush=True)
        return

    cfg = yaml.safe_load(open(CFG))
    eng = VLLMEngine(cfg, CKPT, gpu_memory_utilization=0.9)
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    sp = SamplingParams(n=N, temperature=TEMP, top_p=TOP_P, max_tokens=eng.max_new_tokens)

    for c in range(0, len(todo), CHUNK):
        chunk = todo[c:c + CHUNK]
        prompts = [TokensPrompt(prompt_token_ids=eng.tokenizer(build_prompt(qmap[p][0]))["input_ids"])
                   for p in chunk]
        outs = eng.llm.generate(prompts, sp, lora_request=eng.lora_request)
        for pid, o in zip(chunk, outs):
            q, gt = qmap[pid]
            f = os.path.join(OUT, f"{pid[0]}__{pid[1]}.jsonl")
            with open(f, "w") as fh:
                fh.write(json.dumps({"_meta": {"pid": f"{pid[0]}#{pid[1]}",
                                               "bench": pid[0], "i": pid[1],
                                               "gt": gt, "n": N, "temp": TEMP,
                                               "top_p": TOP_P}}) + "\n")
                for s, comp in enumerate(o.outputs):
                    fh.write(json.dumps({"s": s, "text": comp.text}) + "\n")
        print(f"  chunk {c//CHUNK+1}: +{len(chunk)} soal (total {c+len(chunk)}/{len(todo)})", flush=True)

    print("GENERATE selesai.", flush=True)


if __name__ == "__main__":
    main()
