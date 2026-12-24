"""
Dataset loader untuk ReSocratic-29k.
Format tiap item: {"question": str, "solution": str, "code": str, "answer": float}
"""
import json
import os
from torch.utils.data import Dataset

# Model family switches the chat-template wrapper (default qwen -> unchanged behaviour).
# Set MODEL_FAMILY=llama for Llama-3.x. The [REASONING][FORMULA][CODE] CONTENT is identical;
# only the chat wrapper + turn-end token differ.
_FAMILY = os.environ.get("MODEL_FAMILY", "qwen").lower()
_TURN_END = {"llama": "<|eot_id|>",
             "deepseek": "<｜end▁of▁sentence｜>"}.get(_FAMILY, "<|im_end|>")


SYSTEM_PROMPT = """You are an expert Operations Research solver.
Given an optimization problem in natural language, you must:

1. Analyze the problem (reasoning and constraints)
2. Formulate the mathematical model (objective + constraints)
3. Write executable Python code using PySCIPOpt to solve it

Structure your response in exactly three parts:
[REASONING] ... [/REASONING]
[FORMULA] ... [/FORMULA]
[CODE]
```python
...
```
[/CODE]"""


def build_prompt(question: str) -> str:
    """Chat-template prompt ending at the assistant turn (model-family aware)."""
    if _FAMILY == "llama":
        return ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                f"{SYSTEM_PROMPT}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
                f"{question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
    if _FAMILY == "deepseek":
        # deepseek-math-7b-instruct: BOS + raw system prefix + User/Assistant turns
        return (f"<｜begin▁of▁sentence｜>{SYSTEM_PROMPT}\n\n"
                f"User: {question}\n\nAssistant: ")
    return (f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{question}<|im_end|>\n"
            f"<|im_start|>assistant\n")


def get_solution(item: dict) -> str:
    """NL reasoning/formula. ReSocratic-29k pakai `nl_solution`."""
    return item.get("nl_solution") or item.get("solution") or ""


def get_code(item: dict) -> str:
    """Kode PySCIPOpt. ReSocratic-29k pakai `code_solution`."""
    return item.get("code_solution") or item.get("code") or ""


def build_completion(item: dict) -> str:
    """
    Bangun target completion 3-segmen untuk SFT dari item ReSocratic.
    `nl_solution` berisi derivasi (variabel + objektif + kendala); kita pisah
    pada penanda "## Define Objective Function" menjadi REASONING vs FORMULA.
    """
    nl = get_solution(item)
    code = get_code(item)

    marker = "## Define Objective Function"
    if marker in nl:
        idx = nl.index(marker)
        reasoning = nl[:idx].strip()
        formula = nl[idx:].strip()
    else:
        reasoning = "Analyzing the problem and defining the decision variables."
        formula = nl.strip()

    return (f"[REASONING]\n{reasoning}\n[/REASONING]\n"
            f"[FORMULA]\n{formula}\n[/FORMULA]\n"
            f"[CODE]\n```python\n{code}\n```\n[/CODE]{_TURN_END}")


class ReSocraticDataset(Dataset):
    def __init__(self, data: list, tokenizer, max_length: int = 4096,
                 for_rlvr: bool = False):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.for_rlvr = for_rlvr  # RLVR hanya butuh prompt, bukan full completion

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        question = item["question"]
        prompt = build_prompt(question)

        if self.for_rlvr:
            # RLVR: return prompt saja untuk rollout
            return {
                "prompt": prompt,
                "ground_truth": item.get("answer"),
                "reference_formula": item.get("solution"),
            }

        # SFT: return full sequence (prompt + completion).
        # Label prompt di-mask (-100) agar loss hanya pada completion.
        completion = build_completion(item)
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        full_ids = self.tokenizer(
            prompt + completion,
            max_length=self.max_length,
            truncation=True,
            add_special_tokens=False,
        )["input_ids"]

        labels = list(full_ids)
        n_prompt = min(len(prompt_ids), len(labels))
        for i in range(n_prompt):
            labels[i] = -100

        return {
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels,
        }


def load_resocratic(data_path: str) -> list:
    with open(data_path) as f:
        data = json.load(f)
    if isinstance(data, dict):
        # beberapa format pakai key "data"
        if "data" in data:
            data = data["data"]
        else:
            data = list(data.values())[0]
    return data


def build_rlvr_hf_dataset(data: list, require_ground_truth: bool = True):
    """
    Bangun datasets.Dataset untuk TRL GRPOTrainer.
    GRPOTrainer membutuhkan kolom "prompt"; kolom ekstra (ground_truth,
    reference_formula) diteruskan sebagai kwargs ke reward function.

    GUARD `require_ground_truth` — mencegah bug 2026-07-12 terulang:
    ReSocratic-29k mentah TIDAK punya key "answer", jadi `item.get("answer")`
    mengembalikan None untuk SELURUH 29.164 item. Di solver.py, cek wrong_value
    DILEWATI kalau ground_truth None -> setiap kode yang sekadar jalan dinilai
    "correct" (L5=0.8). Reward jadi tidak memverifikasi apa pun, dan GRPO belajar
    "hasilkan kode yang jalan", bukan "hasilkan model yang benar" -- jalan termudah
    ke 0.8 adalah MEMBUANG constraint sulit. Kegagalannya SENYAP: tak ada error,
    training terlihat normal, model justru memburuk.

    Kunci jawaban dibangun oleh 01_training_data/build_ground_truth.py + finalize_ground_truth.py
    -> data/resocratic_29k_final.json (22.290 item, kunci dari eksekusi kode contoh
    APA ADANYA; item ill-posed sudah disaring). Pakai file ITU, bukan yang mentah.
    """
    from datasets import Dataset as HFDataset

    n_missing = sum(1 for item in data if item.get("answer") is None)
    if require_ground_truth and n_missing:
        raise ValueError(
            f"{n_missing}/{len(data)} item TANPA kunci jawaban (key 'answer').\n"
            f"  RLVR tanpa kunci = reward tidak memverifikasi apa pun: setiap kode\n"
            f"  yang jalan dinilai 'correct' (L5), dan model belajar membuang\n"
            f"  constraint agar selalu menghasilkan angka.\n"
            f"  Pakai data/resocratic_29k_final.json (bukan resocratic_29k.json),\n"
            f"  atau bangun dulu: .venv/bin/python 01_training_data/build_ground_truth.py\n"
            f"                    .venv/bin/python 01_training_data/finalize_ground_truth.py"
        )

    records = {
        "prompt": [build_prompt(item["question"]) for item in data],
        "ground_truth": [item.get("answer") for item in data],
        "reference_formula": [get_solution(item) for item in data],
        # untuk structure-aware reward (p2): kode referensi sbg acuan struktur
        "reference_code": [get_code(item) for item in data],
    }
    return HFDataset.from_dict(records)
