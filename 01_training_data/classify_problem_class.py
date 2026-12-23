"""
BAGIAN 1 — Klasifikasi kelas-masalah OR (jalur A: LLM, taksonomi tetap).

Kelas OR kanonik TIDAK ada di data mana pun -> harus diklasifikasi. Training punya
code_solution (struktur), benchmark cuma teks. Supaya skema IDENTIK untuk keduanya
(agar overlap/OOD sahih), klasifikasi dari TEKS SOAL memakai LLM yang menalar
struktur (bukan cocok-kata permukaan). Label DIPAKSA valid via structured_outputs
choice vLLM -> tak mungkin keluar kelas di luar taksonomi.

Classifier = Qwen2.5-7B-Instruct DASAR (bukan LoRA OR kita) -> netral, tak bias ke
gaya jawaban kita. Greedy (temp=0) -> deterministik.

Validasi: --sample dulu (stratified training+benchmark), cek distribusi + contoh
manual. Kalau taksonomi/prompt waras, baru --source all.

Output: logs/class_<source>.jsonl  {src, i, question[:120], klass}
Pakai:
  uji : .venv-vllm/bin/python 01_training_data/classify_problem_class.py --sample 180
  full: .venv-vllm/bin/python 01_training_data/classify_problem_class.py --source benchmarks
        .venv-vllm/bin/python 01_training_data/classify_problem_class.py --source training
"""
import argparse
import json
import os
import random

# Taksonomi OR kanonik. Definisi 1-baris membantu LLM menalar STRUKTUR, bukan kata.
TAXONOMY = {
    "production_mix": "decide quantities of products to make to max profit under resource limits",
    "blending_diet": "mix ingredients to meet nutrient/spec requirements at min cost",
    "transportation": "ship goods from supplies to demands minimizing shipping cost",
    "assignment": "assign agents to tasks one-to-one (each exactly once) optimizing cost",
    "knapsack_selection": "select a subset of items under a single budget/capacity to max value",
    "bin_packing_cutting": "pack items into bins / cut stock minimizing bins or waste",
    "facility_location": "choose which facilities to open and how to serve demand",
    "network_flow": "flow on a graph: max-flow, min-cost-flow, or shortest path",
    "routing_tsp_vrp": "find routes visiting nodes (traveling salesman / vehicle routing)",
    "scheduling": "schedule jobs/tasks/shifts over time or machines (sequencing, timing)",
    "covering_partitioning": "set cover / set partition / packing over subsets",
    "resource_allocation": "allocate limited resources/budget across activities (generic LP)",
    "inventory_lot_sizing": "decide order/production quantities over periods (inventory, lot sizing)",
    "portfolio_finance": "financial allocation: portfolio, investment mix under risk/return",
    "other": "none of the above fits",
}
CHOICES = list(TAXONOMY.keys())

SYS = (
    "You are an Operations Research expert. Classify each optimization word problem "
    "into exactly ONE canonical problem class based on its UNDERLYING STRUCTURE "
    "(decision variables, objective, constraints) — NOT on surface keywords. "
    "Answer with only the class label."
)
TAX_TEXT = "\n".join(f"- {k}: {v}" for k, v in TAXONOMY.items())


def build_msg(question, tok):
    user = (f"Problem classes:\n{TAX_TEXT}\n\n"
            f"Problem:\n{question.strip()[:2500]}\n\n"
            f"Which single class best fits its structure?")
    return tok.apply_chat_template(
        [{"role": "system", "content": SYS}, {"role": "user", "content": user}],
        tokenize=False, add_generation_prompt=True)


def load_sources():
    src = {}
    tr = json.load(open("data/resocratic_29k_final.json"))
    src["training"] = [(i, it["question"]) for i, it in enumerate(tr)]
    for b in ["optibench", "nl4opt", "mamo_easy", "mamo_complex", "industryor", "optmath"]:
        d = json.load(open(f"data/benchmarks/{b}.json"))
        d = d if isinstance(d, list) else d.get("data", list(d.values())[0])
        src[b] = [(i, it["question"]) for i, it in enumerate(d)]
    return src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=0,
                    help="uji: N item stratified (training + tiap benchmark)")
    ap.add_argument("--source", default=None,
                    help="'training' | 'benchmarks' | nama benchmark tunggal")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    from transformers import AutoTokenizer

    MODEL = "Qwen/Qwen2.5-7B-Instruct"
    tok = AutoTokenizer.from_pretrained(MODEL)

    allsrc = load_sources()

    # Tentukan pekerjaan
    jobs = []  # (src, i, question)
    if args.sample:
        random.seed(args.seed)
        per_bench = args.sample // 7
        for s, items in allsrc.items():
            k = per_bench if s != "training" else args.sample - per_bench * 6
            for i, q in random.sample(items, min(k, len(items))):
                jobs.append((s, i, q))
    else:
        if args.source == "training":
            names = ["training"]
        elif args.source == "benchmarks":
            names = [k for k in allsrc if k != "training"]
        elif args.source in allsrc:
            names = [args.source]
        else:
            raise SystemExit("--source: training | benchmarks | <nama benchmark>")
        for s in names:
            for i, q in allsrc[s]:
                jobs.append((s, i, q))

    print(f"[classify] {len(jobs)} soal | model={MODEL} | {len(CHOICES)} kelas", flush=True)

    llm = LLM(model=MODEL, dtype="bfloat16", gpu_memory_utilization=0.85,
              max_model_len=3072, enable_prefix_caching=True)
    sp = SamplingParams(temperature=0.0, max_tokens=24,
                        structured_outputs=StructuredOutputsParams(choice=CHOICES))
    prompts = [build_msg(q, tok) for _, _, q in jobs]
    outs = llm.generate(prompts, sp)

    from collections import Counter, defaultdict
    recs = []
    dist = defaultdict(Counter)
    for (s, i, q), o in zip(jobs, outs):
        klass = o.outputs[0].text.strip()
        if klass not in TAXONOMY:  # jaga-jaga (choice mestinya menjamin)
            klass = "other"
        recs.append({"src": s, "i": i, "q": q[:120], "klass": klass})
        dist[s][klass] += 1

    tag = "sample" if args.sample else (args.source or "all")
    out = f"logs/class_{tag}.jsonl"
    with open(out, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")

    print("\n=== DISTRIBUSI KELAS per sumber ===")
    for s, c in dist.items():
        tot = sum(c.values())
        top = ", ".join(f"{k} {v}" for k, v in c.most_common(6))
        print(f"\n{s} (n={tot}):\n  {top}")
    if args.sample:
        print("\n=== 15 CONTOH untuk cek manual ===")
        for r in recs[:15]:
            print(f"[{r['klass']:<22}] ({r['src']}) {r['q'][:80]}")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
