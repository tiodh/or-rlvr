"""
TAMBALAN: sinkronisasi ADAPTER-ONLY dari TRL ke vLLM (QLoRA + colocate).

MASALAH YANG DITAMBAL (terukur 2026-07-13, bukan dugaan)
--------------------------------------------------------
TRL `VLLMGeneration.sync_weights()` menyinkronkan model PEFT dgn cara:

    model.merge_adapter()
    for name, param in model.named_parameters():
        llm_model.load_weights([(name, param.data)])   # <-- HANYA param.data
    model.unmerge_adapter()

Pada model 4-bit (QLoRA), `param.data` adalah blob uint8 nf4 TERKOMPRESI. Kunci
pembukanya (`quant_state`: absmax, skala, blocksize) disimpan TERPISAH dan
TIDAK PERNAH ikut dikirim. Grep `quant_state|Params4bit|dequantize` di seluruh
jalur sinkronisasi TRL 1.6.0: NOL kemunculan.

Akibatnya vLLM memegang byte terkompresi tanpa kuncinya -> bobot acak -> rollout
SAMPAH TOTAL (token acak lintas bahasa, mentok max_completion_length).
Reward jadi seragam L0 -> advantage GRPO = 0 -> RLVR TIDAK BELAJAR APA PUN
sambil tetap membakar GPU. Kegagalannya SENYAP: tak ada error sama sekali.

Diperparah `llm.sleep(level=2)` (vllm_generation.py:365): level 2 MEMBUANG bobot
vLLM, mengandalkan load_weights untuk memulihkannya -- jalur yang justru rusak itu.

Isu upstream (keduanya MASIH TERBUKA per 2026-07-13):
  #4973  QLoRA + vLLM: shape mismatch saat merge_adapter
  #5975  usulan `vllm_lora_sync` (adapter-only) -- BELUM ADA PR, BELUM DIRILIS
Axolotl & verl sudah memakai pendekatan adapter-only ini.

BUKTI TAMBALAN INI BENAR (tools/isolate_vllm_bnb.py)
-----------------------------------------------------
  vLLM 4-bit, TANPA LoRA          -> WARAS (finish=stop, kode OR benar)
  vLLM 4-bit, DENGAN LoRA statis  -> WARAS (finish=stop, kode OR benar)
  vLLM 4-bit + LoRA + sync TRL    -> SAMPAH (4/4 rollout)
Jadi 4-bit dan LoRA baik-baik saja; yang rusak HANYA sinkronisasi TRL.

CARA KERJA TAMBALAN
-------------------
Selama training LoRA, BOBOT BASIS TIDAK PERNAH BERUBAH -- hanya adapter. Jadi:
  1. vLLM dibuat dgn enable_lora=True (basis 4-bit dimuat SEKALI, dibiarkan diam).
  2. Tiap langkah: simpan HANYA adapter (161 jt param) ke disk, lalu suruh vLLM
     memuatnya via LoRARequest dgn id BARU (id baru = paksa muat ulang, bukan cache).
  3. load_weights() yang rusak itu TIDAK PERNAH dipanggil lagi.
  4. sleep dipaksa level=1 (bobot dititipkan ke RAM, dipulihkan saat wake_up),
     BUKAN level=2 yang membuangnya -- karena tak ada lagi yang mengunggah ulang.

Bonus: menyalin 161 jt param jauh lebih ringan daripada 7,6 miliar tiap langkah.
"""
import logging
import os
import shutil

logger = logging.getLogger("rlvr.vllm_patch")

ADAPTER_DIR = "./checkpoints/_vllm_lora_sync"


def apply_vllm_lora_patch(max_lora_rank: int = 64, adapter_dir: str = ADAPTER_DIR):
    """Pasang tambalan. Panggil SEBELUM GRPOTrainer dibuat."""
    from trl.generation import vllm_generation as vg
    from vllm.lora.request import LoRARequest

    if getattr(vg, "_ADAPTER_ONLY_PATCHED", False):
        return
    vg._ADAPTER_ONLY_PATCHED = True

    os.makedirs(adapter_dir, exist_ok=True)

    # ---- 1) LLM dibuat dgn LoRA aktif, dan sleep dipaksa level 1 -------------
    _OrigLLM = vg.LLM

    def _LLM(*a, **kw):
        kw.setdefault("enable_lora", True)
        kw.setdefault("max_lora_rank", max_lora_rank)
        llm = _OrigLLM(*a, **kw)

        # sleep(level=2) MEMBUANG bobot. Dgn adapter-only sync tak ada lagi yang
        # mengunggah bobot basis kembali -> vLLM bangun tanpa bobot -> sampah.
        # level=1 menitipkan bobot ke RAM dan memulihkannya saat wake_up.
        _orig_sleep = llm.sleep

        def _sleep(level=1):
            return _orig_sleep(level=1)

        llm.sleep = _sleep

        # Sisipkan lora_request ke SETIAP generate. TRL memanggil
        # self.llm.generate(prompts, sampling_params=..., use_tqdm=False)
        # tanpa tahu-menahu soal LoRA.
        _orig_generate = llm.generate

        def _generate(*ga, **gkw):
            lr = getattr(llm, "_trl_lora_request", None)
            if lr is not None and "lora_request" not in gkw:
                gkw["lora_request"] = lr
            return _orig_generate(*ga, **gkw)

        llm.generate = _generate
        return llm

    vg.LLM = _LLM

    # ---- 2) sync_weights: kirim ADAPTER saja, jangan sentuh bobot basis ------
    def sync_weights(self):
        if self.mode != "colocate":
            raise NotImplementedError(
                "Tambalan adapter-only baru mendukung vllm_mode='colocate'."
            )

        # Bobot vLLM harus terpetakan sebelum dipakai (sleep level 1 -> wake).
        if self.enable_sleep_mode:
            from trl.generation.vllm_generation import empty_cache
            empty_cache()
            self.llm.wake_up(tags=["weights"])

        step = getattr(self, "_lora_step", 0) + 1
        self._lora_step = step

        path = os.path.join(adapter_dir, f"step_{step}")
        model = self.accelerator.unwrap_model(self.model)
        # save_pretrained pada PeftModel menulis HANYA adapter (~322 MB bf16),
        # bukan 7,6 miliar bobot basis.
        model.save_pretrained(path, safe_serialization=True)

        # id HARUS baru tiap langkah: vLLM men-cache adapter berdasarkan int id.
        # Kalau id dipakai ulang, vLLM memakai adapter LAMA dan policy jadi basi
        # -- gagal senyap lagi, kali ini berupa rollout off-policy.
        self.llm._trl_lora_request = LoRARequest(f"policy_{step}", step, path)

        # Buang adapter langkah sebelumnya (1000 langkah x 322 MB = 322 GB).
        old = os.path.join(adapter_dir, f"step_{step - 1}")
        if step > 1 and os.path.isdir(old):
            shutil.rmtree(old, ignore_errors=True)

        if step == 1:
            logger.info(f"[patch] sinkronisasi ADAPTER-ONLY aktif -> {path}")

    vg.VLLMGeneration.sync_weights = sync_weights
    logger.info("[patch] TRL sync_weights diganti: adapter-only (bug QLoRA+vLLM #4973/#5975)")
