"""
Evaluator: jalankan model pada benchmark dan hitung pass@1.
Dijalankan setiap kali ada checkpoint baru.

Dua backend generasi (pilih lewat `evaluation.backend` di config):

  hf    -> transformers .generate(), base bnb-nf4, batch=1. LAMA (~27 tok/dtk)
           dan skornya UNDERSTATED: nf4 = kuantisasi lossy. Dipertahankan hanya
           sebagai referensi historis.
  vllm  -> vLLM, bf16, continuous batching. ~61x lebih cepat DAN lebih akurat
           (Coder 41.87%->47.90%, Instruct 44.49%->51.71%; lihat CHANGELOG 2026-07-12).
           DEFAULT & yang dipakai untuk semua angka yang dilaporkan.

Kenapa vLLM dipanggil lewat SUBPROCESS, bukan di-import:
vLLM butuh torch 2.11 (.venv-vllm), training/skoring pakai torch 2.12 (.venv).
Menyatukannya = menurunkan versi torch di venv training. Jadi: generasi dijalankan
di .venv-vllm sebagai proses terpisah (menulis JSONL), skoring SCIP tetap di sini.
JANGAN mencampur angka hf(nf4) dan vllm(bf16) dalam satu tabel.
"""
import os
import sys
import json
import subprocess
import torch
from datetime import datetime
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from .benchmarks import load_benchmark, BenchmarkSample
from ..reward.solver import SCIPSandbox
from ..data.dataset import build_prompt
from ..utils.logger import get_logger

logger = get_logger("evaluator")

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _is_adapter_dir(path: str) -> bool:
    return os.path.exists(os.path.join(path, "adapter_config.json"))


class Evaluator:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.sandbox = SCIPSandbox(timeout=cfg["reward"]["timeout_seconds"])
        self.results_dir = cfg["evaluation"]["output_dir"]
        self.backend = cfg["evaluation"].get("backend", "vllm")
        if self.backend not in ("hf", "vllm"):
            raise ValueError(
                f"evaluation.backend harus 'hf' atau 'vllm', bukan {self.backend!r}"
            )
        os.makedirs(self.results_dir, exist_ok=True)

    def evaluate_checkpoint(self, checkpoint_path: str) -> dict:
        """Evaluasi satu checkpoint di semua benchmark."""
        logger.info(f"Evaluating: {checkpoint_path}  [backend={self.backend}]")

        # checkpoint name sebagai identifier; sanitasi agar aman jadi nama file
        ckpt_name = checkpoint_path.strip("/").replace("/", "__")
        suffix = "" if self.backend == "hf" else f"__{self.backend}"
        result_file = os.path.join(self.results_dir, f"{ckpt_name}{suffix}.json")

        if os.path.exists(result_file):
            logger.info(f"Already evaluated: {ckpt_name}, skipping.")
            with open(result_file) as f:
                return json.load(f)

        # vLLM: generasi SELURUH benchmark dilakukan lebih dulu di proses terpisah
        # (model dimuat sekali). Hasilnya JSONL berisi teks, yang lalu diskor di sini.
        gen_texts = None
        model = tokenizer = None
        if self.backend == "vllm":
            # `vllm_tag` memakai ulang generasi yang SUDAH ada di results/vllm/<tag>/
            # (mis. tag "instruct" dari re-run 2026-07-12) -> hemat ~25 mnt GPU.
            tag = self.cfg["evaluation"].get("vllm_tag") or ckpt_name
            gen_texts = self._generate_all_vllm(checkpoint_path, tag)
        else:
            model, tokenizer = self._load_model(checkpoint_path)

        all_results = {
            "checkpoint": checkpoint_path,
            "backend": self.backend,
            "timestamp": datetime.now().isoformat(),
            "benchmarks": {}
        }

        for bm_cfg in self.cfg["evaluation"]["benchmarks"]:
            name = bm_cfg["name"]
            path = bm_cfg["path"]
            if not os.path.exists(path):
                logger.warning(f"Benchmark not found: {path}, skipping.")
                continue

            logger.info(f"  Benchmark: {name}")
            samples = load_benchmark(name, path)
            if self.cfg["evaluation"]["num_samples"]:
                samples = samples[:self.cfg["evaluation"]["num_samples"]]

            cache_path = os.path.join(
                self.results_dir, f".cache__{ckpt_name}{suffix}__{name}.jsonl"
            )
            result = self._eval_benchmark(
                model, tokenizer, samples, name, cache_path,
                texts=(gen_texts or {}).get(name),
            )
            all_results["benchmarks"][name] = result
            logger.info(f"  {name}: pass@1 = {result['pass_at_1']:.4f}")

        # Compute average
        scores = [v["pass_at_1"] for v in all_results["benchmarks"].values()]
        all_results["average"] = sum(scores) / len(scores) if scores else 0.0

        # micro-avg (dibobot jumlah sampel) -- inilah angka yang dilaporkan;
        # `average` = rata-rata makro, bias ke benchmark kecil.
        n_tot = sum(v["n_samples"] for v in all_results["benchmarks"].values())
        n_cor = sum(v["n_correct"] for v in all_results["benchmarks"].values())
        all_results["micro_average"] = n_cor / n_tot if n_tot else 0.0
        all_results["n_samples"] = n_tot
        all_results["n_correct"] = n_cor

        with open(result_file, "w") as f:
            json.dump(all_results, f, indent=2)

        logger.info(f"Macro-avg: {all_results['average']:.4f}  "
                    f"Micro-avg: {all_results['micro_average']:.4f} "
                    f"({n_cor}/{n_tot})")
        logger.info(f"Results saved to {result_file}")

        # Cleanup model dari memory
        if model is not None:
            del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return all_results

    def _generate_all_vllm(self, checkpoint_path: str, tag: str) -> dict:
        """
        Jalankan 06_frontier/vllm_full_eval.py di .venv-vllm (proses terpisah, torch 2.11),
        lalu baca JSONL-nya. Skrip itu meng-SKIP benchmark yang JSONL-nya sudah ada,
        jadi aman diulang setelah crash. Return {benchmark: [teks, ...]}.
        """
        eval_cfg = self.cfg["evaluation"]
        py = eval_cfg.get("vllm_python", "./.venv-vllm/bin/python")
        py = py if os.path.isabs(py) else os.path.join(_REPO_ROOT, py)
        if not os.path.exists(py):
            raise FileNotFoundError(
                f"Interpreter vLLM tak ada: {py}\n"
                "Backend 'vllm' butuh venv terpisah (torch 2.11):\n"
                "  python3 -m venv .venv-vllm && .venv-vllm/bin/pip install vllm\n"
                "Atau set evaluation.backend: hf di config."
            )

        cfg_path = self.cfg.get("_config_path")
        if not cfg_path:
            raise ValueError(
                "Backend 'vllm' butuh cfg['_config_path'] (path file YAML) supaya "
                "subprocess bisa memuat config yang sama. Diset oleh load_config()."
            )

        outdir = os.path.join(_REPO_ROOT, "results", "vllm", tag)
        cmd = [py, os.path.join(_REPO_ROOT, "scripts", "vllm_full_eval.py"),
               "--config", cfg_path, "--checkpoint", checkpoint_path, "--tag", tag]
        env = dict(os.environ)
        # flashinfer meng-JIT-compile kernel CUDA -> butuh nvcc; mesin ini cuma
        # punya driver. Greedy (temperature=0) -> sampler tak mengubah hasil.
        env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

        logger.info(f"  [vllm] generasi via subprocess: {' '.join(cmd)}")
        proc = subprocess.run(cmd, cwd=_REPO_ROOT, env=env,
                              stdout=sys.stdout, stderr=sys.stderr)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Generasi vLLM gagal (exit={proc.returncode}). "
                f"Benchmark yang sudah selesai tersimpan di {outdir} dan akan "
                "di-SKIP kalau dijalankan ulang."
            )

        texts = {}
        for bm_cfg in self.cfg["evaluation"]["benchmarks"]:
            name = bm_cfg["name"]
            jf = os.path.join(outdir, f"{name}.jsonl")
            if not os.path.exists(jf):
                continue
            rows = []
            with open(jf) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if "_meta" in rec:      # baris pertama = metadata, bukan sampel
                        continue
                    rows.append(rec)
            rows.sort(key=lambda r: r["i"])
            texts[name] = [r["text"] for r in rows]
            logger.info(f"  [vllm] {name}: {len(rows)} generasi dibaca")
        return texts

    def _eval_benchmark(self, model, tokenizer,
                        samples, name: str, cache_path: str = None,
                        texts: list = None) -> dict:
        # texts != None -> generasi sudah dilakukan di muka (backend vllm); di sini
        # tinggal skoring SCIP. texts == None -> backend hf, generate per sampel.
        if texts is not None and len(texts) != len(samples):
            raise ValueError(
                f"{name}: jumlah generasi vLLM ({len(texts)}) != jumlah sampel "
                f"({len(samples)}). Hapus results/vllm/*/{name}.jsonl lalu ulangi."
            )

        # Cache per-sampel (JSONL) agar tahan crash (SIGILL/hardware): tiap sampel
        # yang sudah dinilai di-skip saat restart. Key = indeks sampel.
        done = {}
        if cache_path and os.path.exists(cache_path):
            with open(cache_path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        done[rec["i"]] = rec
                    except (json.JSONDecodeError, KeyError):
                        continue
            if done:
                logger.info(f"    resume {name}: {len(done)} sampel dari cache")

        details = [None] * len(samples)
        for i, rec in done.items():
            if 0 <= i < len(samples):
                details[i] = rec

        cache_f = open(cache_path, "a") if cache_path else None
        try:
            for i, sample in enumerate(tqdm(samples, desc=name)):
                if details[i] is not None:
                    continue
                if texts is not None:
                    generated = texts[i]
                else:
                    generated = self._generate(model, tokenizer, sample.question)
                result = self.sandbox.run(
                    generated,
                    ground_truth=sample.ground_truth,
                    reference_formula=sample.reference_formula,
                )
                rec = {
                    "i": i,
                    "question": sample.question[:100],
                    "status": result.status,
                    "correct": result.status in ("correct", "correct_formula"),
                }
                details[i] = rec
                if cache_f:
                    cache_f.write(json.dumps(rec) + "\n")
                    cache_f.flush()
                    os.fsync(cache_f.fileno())
        finally:
            if cache_f:
                cache_f.close()

        correct = sum(1 for d in details if d and d["correct"])
        return {
            "pass_at_1": correct / len(samples) if samples else 0.0,
            "n_samples": len(samples),
            "n_correct": correct,
            "details": details,
        }

    def _generate(self, model, tokenizer, question: str,
                  max_new_tokens: int = None) -> str:
        if max_new_tokens is None:
            # benchmark sulit (optmath/mamo_complex) kepotong di 2048 -> format_error;
            # bisa dinaikkan lewat config evaluation.max_new_tokens.
            max_new_tokens = self.cfg.get("evaluation", {}).get("max_new_tokens", 2048)
        prompt = build_prompt(question)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,      # greedy untuk evaluasi (pass@1)
                pad_token_id=tokenizer.eos_token_id,
            )
        return tokenizer.decode(
            output[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )

    def _load_model(self, checkpoint_path: str):
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        if _is_adapter_dir(checkpoint_path):
            # Checkpoint adalah adapter LoRA -> muat base + adapter.
            base = AutoModelForCausalLM.from_pretrained(
                self.cfg["model"]["name"],
                quantization_config=bnb_cfg,
                device_map="auto",
                trust_remote_code=True,
            )
            model = PeftModel.from_pretrained(base, checkpoint_path)
        else:
            model = AutoModelForCausalLM.from_pretrained(
                checkpoint_path,
                quantization_config=bnb_cfg,
                device_map="auto",
                trust_remote_code=True,
            )
        model.eval()

        # tokenizer dari checkpoint jika ada, kalau tidak dari base model
        tok_src = checkpoint_path if os.path.exists(
            os.path.join(checkpoint_path, "tokenizer_config.json")
        ) else self.cfg["model"]["name"]
        tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return model, tokenizer

    def print_summary(self):
        """Print tabel hasil semua checkpoint yang sudah dievaluasi."""
        results = []
        for fname in sorted(os.listdir(self.results_dir)):
            if not fname.endswith(".json"):
                continue
            with open(os.path.join(self.results_dir, fname)) as f:
                r = json.load(f)
            # lewati file JSON yang bukan hasil-eval per-checkpoint
            # (mis. error_samples.json = list, atau dict tanpa "checkpoint")
            if not isinstance(r, dict) or "checkpoint" not in r:
                continue
            row = {"checkpoint": r["checkpoint"]}
            for bm, val in r.get("benchmarks", {}).items():
                row[bm] = f"{val['pass_at_1']:.4f}"
            row["avg"] = f"{r.get('average', 0):.4f}"
            results.append(row)

        if not results:
            logger.info("No results yet.")
            return

        # kumpulkan semua kolom (union) agar tabel konsisten
        keys = ["checkpoint"]
        for row in results:
            for k in row:
                if k not in keys:
                    keys.append(k)

        header = " | ".join(f"{k:20s}" for k in keys)
        logger.info("=" * len(header))
        logger.info(header)
        logger.info("=" * len(header))
        for row in results:
            logger.info(" | ".join(f"{str(row.get(k, '-')):20s}" for k in keys))
