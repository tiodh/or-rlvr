"""
TES PEMISAH: apakah keluaran sampah di RLVR berasal dari vLLM+bitsandbytes,
atau dari sinkronisasi bobot TRL?

Smoke RLVR (2026-07-13) menghasilkan rollout SAMPAH TOTAL (token acak lintas
bahasa, mentok 4096 token). Adapter yang SAMA menghasilkan 52,25% saat dipakai
eval vLLM bf16 -> checkpoint-nya SEHAT. Jadi kerusakan ada di jalur RLVR.

Jalur RLVR punya DUA hal yang tidak ada di jalur eval:
  (a) vLLM dimuat 4-bit (quantization="bitsandbytes"), bukan bf16
  (b) TRL me-merge LoRA lalu MENYALIN bobot ke engine vLLM tiap langkah

Skrip ini membuang (b) sepenuhnya -- vLLM murni, tanpa TRL. Yang tersisa cuma (a).

  A. 4-bit, TANPA LoRA   -> menguji jalur bnb vLLM itu sendiri
  B. 4-bit, DENGAN LoRA  -> menguji bnb + LoRA statis (tanpa sinkronisasi TRL)

TAFSIR:
  A sampah              -> jalur bnb vLLM RUSAK. Colocate-4bit tak bisa dipakai.
  A waras, B sampah     -> bnb OK, tapi LoRA di atas bnb rusak.
  A & B waras           -> keduanya OK -> penyebabnya SINKRONISASI BOBOT TRL.

Pakai: .venv-rl/bin/python tools/isolate_vllm_bnb.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

from orlib.data.dataset import build_prompt  # noqa: E402

BASE = "Qwen/Qwen2.5-7B-Instruct"
LORA = "./checkpoints/sft_instruct/final"

Q = [
    "A factory makes chairs and tables. Each chair needs 2 hours of labor and "
    "gives $30 profit. Each table needs 4 hours and gives $50 profit. There are "
    "100 labor hours available. Maximize profit.",
    "A company ships goods from 2 warehouses to 3 stores. Minimize total shipping "
    "cost given supply limits of 50 and 60 units, demands of 30, 40 and 40 units, "
    "and unit costs [[4,6,9],[5,3,8]].",
]


def verdict(txt: str) -> str:
    """Sampah vs waras. Kode OR yang benar pasti mengandung penanda ini."""
    marks = sum(m in txt for m in ("pyscipopt", "Model(", "```", "[CODE]", "optimize"))
    return f"WARAS (penanda {marks}/5)" if marks >= 2 else f"SAMPAH (penanda {marks}/5)"


def run(tag: str, use_lora: bool):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    print(f"\n{'='*70}\n{tag}\n{'='*70}", flush=True)
    kw = dict(model=BASE, quantization="bitsandbytes", dtype="bfloat16",
              gpu_memory_utilization=0.55, max_model_len=4096,
              enforce_eager=True, enable_prefix_caching=False)
    if use_lora:
        kw.update(enable_lora=True, max_lora_rank=64)
    llm = LLM(**kw)

    # max_tokens 2048: cukup untuk REASONING+FORMULA+CODE sampai TUNTAS.
    # Sebelumnya 400 -> jawaban terpotong di tengah REASONING, penanda kode belum
    # sempat muncul, dan detektor keliru memvonisnya "SAMPAH". Batas itu MILIK KITA,
    # bukan cacat model. Sekarang dihilangkan agar vonis waras/sampah tak ambigu.
    sp = SamplingParams(temperature=0.0, max_tokens=2048)   # greedy: hilangkan faktor acak
    prompts = [build_prompt(q) for q in Q]
    lr = LoRARequest("sft", 1, LORA) if use_lora else None
    outs = llm.generate(prompts, sp, lora_request=lr)

    res = []
    for i, o in enumerate(outs):
        out = o.outputs[0]
        t = out.text
        v = verdict(t)
        # finish_reason "stop" = model BERHENTI SENDIRI (tuntas).
        # "length" = mentok batas -> vonis apa pun jadi ambigu, harus dilaporkan.
        fin = out.finish_reason
        print(f"\n[{tag} | soal {i}] {v} | {len(t)} char | {len(out.token_ids)} tok "
              f"| finish={fin}" + ("  <-- MENTOK BATAS" if fin == "length" else ""))
        print(repr(t[:320]))
        res.append({"arm": tag, "q": i, "verdict": v, "finish": fin,
                    "n_tok": len(out.token_ids), "text": t})
    return res


def main():
    arm = sys.argv[1] if len(sys.argv) > 1 else "A"
    if arm == "A":
        res = run("A: 4-bit TANPA LoRA (basis Instruct murni)", use_lora=False)
    else:
        res = run("B: 4-bit DENGAN LoRA (adapter SFT)", use_lora=True)
    with open(f"logs/isolate_arm_{arm}.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n-> logs/isolate_arm_{arm}.json")


if __name__ == "__main__":
    main()
