"""
Mesin generasi berbasis vLLM (continuous batching + PagedAttention + CUDA graph).

Kenapa ada: backend HF `model.generate()` + bnb-nf4 + batch=1 hanya mencapai
~28 tok/dtk di RTX 4090 (GPU util 34%, VRAM 7,4/24 GB). Decode batch=1 memaksa
SELURUH bobot (4,3 GB) dibaca dari VRAM untuk menghasilkan 1 token -> memory-bound.
Batching membagi biaya baca-bobot itu ke banyak token sekaligus.

Dipakai untuk: eval (pass@1) dan nanti rollout RLVR/P-GRPO (butuh G sampel/prompt;
di 28 tok/dtk satu epoch RLVR ~13 hari -> tidak layak).

CATATAN PENTING (validitas ilmiah):
- vLLM jalan di bf16, BUKAN bnb-nf4. Beda presisi -> output bisa berbeda di titik
  ambigu. Hasil backend ini TIDAK boleh dicampur satu tabel dengan hasil bnb-nf4;
  bandingkan hanya antar-run dengan backend yang sama.
- Prompt di-tokenize memakai tokenizer yang SAMA (build_prompt + AutoTokenizer),
  lalu token id-nya diberikan langsung ke vLLM -> nol risiko beda tokenisasi.

Venv terpisah: .venv-vllm (vLLM menarik torch 2.11; .venv training pakai 2.12).
"""
import os
from typing import List

from transformers import AutoTokenizer

from ..data.dataset import build_prompt


def _is_adapter_dir(path: str) -> bool:
    return os.path.exists(os.path.join(path, "adapter_config.json"))


class VLLMEngine:
    """Drop-in pengganti Evaluator._generate, tapi batch (bukan satu-satu)."""

    def __init__(self, cfg: dict, checkpoint_path: str,
                 gpu_memory_utilization: float = 0.90,
                 max_model_len: int = None):
        # Sampler flashinfer meng-JIT-compile kernel CUDA saat runtime -> butuh nvcc.
        # Mesin ini hanya punya driver CUDA, bukan toolkit. Matikan sebelum vLLM
        # di-import; sampler PyTorch native dipakai sebagai gantinya (kita greedy,
        # temperature=0, jadi tak ada bedanya secara hasil).
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

        # impor di dalam __init__ supaya modul ini aman di-import dari .venv
        # training (yang tidak punya vLLM) tanpa meledak.
        from vllm import LLM
        from vllm.lora.request import LoRARequest

        self.cfg = cfg
        self.checkpoint_path = checkpoint_path
        self.max_new_tokens = cfg.get("evaluation", {}).get("max_new_tokens", 2048)

        # Window HARUS >= prompt + max_new_tokens. Dulu dipatok 8192; saat
        # max_new_tokens dinaikkan ke 8192, prompt (maks ~900 token) tak lagi muat
        # -> vLLM diam-diam memotong. Default kini dihitung dari max_new_tokens.
        # Bisa di-override lewat evaluation.vllm_max_model_len.
        if max_model_len is None:
            max_model_len = cfg.get("evaluation", {}).get(
                "vllm_max_model_len", self.max_new_tokens + 1024
            )
        print(f"[vllm-engine] max_new_tokens={self.max_new_tokens} "
              f"max_model_len={max_model_len}", flush=True)

        base_model = cfg["model"]["name"]
        self.lora_request = None

        if _is_adapter_dir(checkpoint_path):
            # rank LoRA harus dideklarasikan; default vLLM = 16, adapter kita r=64
            import json
            with open(os.path.join(checkpoint_path, "adapter_config.json")) as f:
                lora_rank = json.load(f)["r"]
            self.llm = LLM(
                model=base_model,
                dtype="bfloat16",
                enable_lora=True,
                max_lora_rank=lora_rank,
                max_model_len=max_model_len,
                gpu_memory_utilization=gpu_memory_utilization,
                trust_remote_code=True,
            )
            self.lora_request = LoRARequest("sft", 1, checkpoint_path)
        else:
            self.llm = LLM(
                model=checkpoint_path,
                dtype="bfloat16",
                max_model_len=max_model_len,
                gpu_memory_utilization=gpu_memory_utilization,
                trust_remote_code=True,
            )

        tok_src = checkpoint_path if os.path.exists(
            os.path.join(checkpoint_path, "tokenizer_config.json")
        ) else base_model
        self.tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)

    def generate(self, questions: List[str]) -> List[str]:
        """Semua pertanyaan dilempar sekaligus; vLLM yang menjadwalkan batch-nya."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        sampling = SamplingParams(
            temperature=0.0,           # greedy, setara do_sample=False (pass@1)
            max_tokens=self.max_new_tokens,
        )
        # tokenisasi identik dengan backend HF -> perbandingan jadi sahih
        prompts = [
            TokensPrompt(prompt_token_ids=self.tokenizer(build_prompt(q))["input_ids"])
            for q in questions
        ]
        outs = self.llm.generate(prompts, sampling, lora_request=self.lora_request)
        # vLLM menjaga urutan output sesuai urutan input
        return [o.outputs[0].text for o in outs]
