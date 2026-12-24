"""
Stage 2: RLVR dengan Posterior-GRPO dan Graded Reward L0-L6.
Menggunakan TRL GRPOTrainer dengan custom reward function.

Catatan API TRL:
- KL penalty dikontrol lewat arg `beta` (BUKAN `kl_coef`). beta=0.0 berarti
  tidak ada KL term -> TRL tidak memuat reference model (P-GRPO: 1 model).
- Jumlah langkah training lewat `max_steps`.
- Reward function menerima (prompts, completions, **kwargs); kolom dataset
  selain "prompt" (ground_truth, reference_formula) datang sebagai kwargs list.
- SFT checkpoint adalah ADAPTER LoRA, bukan full model. Kita muat base model
  4-bit lalu tempelkan adapter SFT sebagai trainable (is_trainable=True), dan
  TIDAK memberi peft_config baru ke GRPOTrainer (melanjutkan adapter SFT).
"""
import os
import torch
from collections import Counter
from trl import GRPOConfig, GRPOTrainer
from peft import PeftModel, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from ..data.dataset import load_resocratic, build_rlvr_hf_dataset
from ..reward.graded import GradedRewardFunction, RewardConfig
from ..utils.logger import get_logger

logger = get_logger("rlvr")


def build_reward_fn(cfg: dict) -> GradedRewardFunction:
    reward_cfg = RewardConfig(**cfg["reward"]["levels"])
    return GradedRewardFunction(
        config=reward_cfg,
        timeout=cfg["reward"]["timeout_seconds"]
    )


def rlvr_reward_wrapper(reward_fn: GradedRewardFunction):
    """
    Wrap GradedRewardFunction untuk interface TRL GRPOTrainer.
    GRPOTrainer memanggil: fn(prompts, completions, **kwargs) -> list[float]
    di mana kwargs berisi kolom dataset ekstra (list selaras dengan completions).
    """
    def reward_function(prompts, completions, ground_truth=None,
                        reference_formula=None, **kwargs):
        n = len(completions)
        if ground_truth is None:
            ground_truth = [None] * n
        if reference_formula is None:
            reference_formula = [None] * n

        rewards, levels = reward_fn(completions, ground_truth, reference_formula)

        # Log distribusi level untuk monitoring
        dist = Counter(levels)
        logger.debug(f"Reward levels: {dict(dist)}")

        return rewards

    # TRL memakai __name__ fungsi sebagai label metrik
    reward_function.__name__ = "graded_reward"
    return reward_function


def _load_policy_model(cfg: dict, sft_checkpoint: str):
    """Muat base 4-bit + adapter SFT (trainable). Return (model, tokenizer)."""
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    base = AutoModelForCausalLM.from_pretrained(
        cfg["model"]["name"],
        quantization_config=bnb_cfg,
        device_map="auto",
        trust_remote_code=True,
    )
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)

    # Tempelkan adapter SFT sebagai trainable -> RL melanjutkan adapter ini.
    model = PeftModel.from_pretrained(base, sft_checkpoint, is_trainable=True)

    tokenizer = AutoTokenizer.from_pretrained(sft_checkpoint, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def run_rlvr(cfg: dict, sft_checkpoint: str = None, resume_from: str = None):
    logger.info("=== Stage 2: RLVR (P-GRPO) ===")

    checkpoint = sft_checkpoint or cfg["rlvr"]["sft_checkpoint"]
    model, tokenizer = _load_policy_model(cfg, checkpoint)

    # Dataset (datasets.Dataset dengan kolom prompt/ground_truth/reference_formula)
    # Kalau rlvr.prompt_path diisi -> pakai UTUH (prompt sudah disaring supaya
    # tiap grup rollout memberi gradien; 01_training_data/filter_rlvr_prompts.py). Tanpa
    # penyaringan, ~72% putaran generasi bergradien-nol (model hafal data training,
    # 95,8% benar). JANGAN displit lagi -- ini memang sudah pool training terkurasi.
    prompt_path = cfg["rlvr"].get("prompt_path")
    if prompt_path:
        train_data = load_resocratic(prompt_path)
        logger.info(f"RLVR prompt TERSARING: {len(train_data)} item dari {prompt_path}")
    else:
        data = load_resocratic(cfg["data"]["resocratic_path"])
        n_train = int(len(data) * cfg["data"]["train_split"])
        train_data = data[:n_train]
        logger.warning(f"RLVR pakai data PENUH ({n_train} item) TANPA penyaringan "
                       f"prompt -> banyak putaran bergradien-nol.")
    train_ds = build_rlvr_hf_dataset(train_data)

    # Reward function
    reward_fn = build_reward_fn(cfg)
    reward_fn_wrapped = rlvr_reward_wrapper(reward_fn)

    rlvr_cfg = cfg["rlvr"]
    # Panjang rollout WAJIB = evaluation.max_new_tokens (4096). Dulu dipakai
    # heuristik max_seq_length//2 = 2048; itu SALAH dan mahal:
    #   - di 2048, optmath 76,5% & mamo_complex 46,0% output kepotong (data:
    #     results/vllm/instruct/*.jsonl; di 4096 tinggal 5,6% total).
    #   - kepotong -> tak ada penutup ``` -> format_error -> reward L0 = 0.0.
    #   - GRPO memakai advantage RELATIF dalam grup: kalau ke-10 rollout satu
    #     prompt kepotong semua -> reward seragam 0 -> advantage 0 -> GRADIEN NOL.
    #     Soal sulit (target riset ini) jadi nol sinyal belajar tapi tetap
    #     membakar compute. Plus mismatch: dilatih @2048, diuji @4096.
    max_completion = rlvr_cfg.get(
        "max_completion_length", cfg["evaluation"]["max_new_tokens"]
    )
    eval_len = cfg["evaluation"]["max_new_tokens"]
    if max_completion != eval_len:
        logger.warning(
            f"rlvr.max_completion_length={max_completion} != "
            f"evaluation.max_new_tokens={eval_len} -> train/test mismatch."
        )
    logger.info(f"max_completion_length = {max_completion}")

    # Guard: TRL memakai steps_per_generation = gradient_accumulation_steps, lalu
    #   generation_batch_size = per_device_batch_size * num_processes * steps_per_generation
    # dan MENOLAK kalau generation_batch_size % num_generations != 0 (grpo_config.py:975),
    # karena satu batch generasi harus berisi grup-grup prompt yang UTUH. Dicek di sini
    # supaya gagal dalam 1 detik, bukan setelah base model 7B selesai dimuat.
    n_gen = rlvr_cfg["num_generations"]
    gen_batch = rlvr_cfg["per_device_batch_size"] * rlvr_cfg["gradient_accumulation_steps"]
    if gen_batch % n_gen != 0:
        raise ValueError(
            f"generation_batch_size ({gen_batch}) tidak habis dibagi num_generations "
            f"({n_gen}).\n  generation_batch_size = per_device_batch_size "
            f"({rlvr_cfg['per_device_batch_size']}) * gradient_accumulation_steps "
            f"({rlvr_cfg['gradient_accumulation_steps']}).\n"
            f"  Perbaiki: set gradient_accumulation_steps ke kelipatan {n_gen}."
        )
    logger.info(f"generation_batch_size = {gen_batch} ({gen_batch // n_gen} prompt "
                f"x {n_gen} rollout per putaran generasi)")

    use_vllm = rlvr_cfg.get("use_vllm", False)
    if use_vllm:
        logger.info(
            f"rollout: vLLM mode={rlvr_cfg.get('vllm_mode', 'colocate')} "
            f"gpu_mem_util={rlvr_cfg.get('vllm_gpu_memory_utilization', 0.3)} "
            f"sleep={rlvr_cfg.get('vllm_enable_sleep_mode', False)}"
        )
        # WAJIB untuk QLoRA: sync_weights bawaan TRL mengirim bobot 4-bit TANPA
        # quant_state -> bobot vLLM acak -> rollout sampah -> reward seragam L0 ->
        # advantage 0 -> RLVR tak belajar apa pun, TANPA error apa pun.
        # Tambalan mengganti jalur itu dgn sinkronisasi adapter-only.
        # Lihat orlib/training/vllm_lora_patch.py (bukti: tools/isolate_vllm_bnb.py).
        # Deteksi 4-bit dgn cara yang SAMA dgn TRL (vllm_generation.py:337-344):
        # kalau ada bnb.nn.Linear4bit, TRL memuat vLLM sbg "bitsandbytes" -> jalur rusak.
        import bitsandbytes as bnb
        is_4bit = any(isinstance(m, bnb.nn.Linear4bit) for _, m in model.named_modules())
        if is_4bit:
            from .vllm_lora_patch import apply_vllm_lora_patch
            apply_vllm_lora_patch(max_lora_rank=cfg["lora"]["r"])
        else:
            logger.warning("policy BUKAN 4-bit -> tambalan adapter-only dilewati")
    else:
        logger.warning(
            "rollout: HF .generate() (~27 tok/dtk) -> 1 epoch = BERHARI-HARI. "
            "Set rlvr.use_vllm: true untuk memakai vLLM."
        )

    grpo_config = GRPOConfig(
        output_dir=rlvr_cfg["output_dir"],
        seed=rlvr_cfg.get("seed", 42),
        data_seed=rlvr_cfg.get("seed", 42),
        max_steps=rlvr_cfg["num_steps"],
        per_device_train_batch_size=rlvr_cfg["per_device_batch_size"],
        gradient_accumulation_steps=rlvr_cfg["gradient_accumulation_steps"],
        learning_rate=rlvr_cfg["learning_rate"],
        num_generations=n_gen,
        temperature=rlvr_cfg["temperature"],
        max_completion_length=max_completion,
        # catatan: trl>=1.x menghapus `max_prompt_length` dari GRPOConfig;
        # truncation prompt kini diatur lewat tokenizer/processing_class.
        save_steps=rlvr_cfg["save_steps"],
        logging_steps=rlvr_cfg["logging_steps"],
        bf16=True,
        gradient_checkpointing=True,
        report_to="none",
        # P-GRPO: beta=0.0 -> tidak ada KL term -> tidak ada reference model.
        beta=rlvr_cfg.get("beta", 0.0),
        # Rollout via vLLM. TRL melihat bnb Linear4bit di policy -> mengirim
        # quantization="bitsandbytes" ke vLLM -> bobot 4-bit (~5,5GB), bukan bf16
        # (15,2GB) -> colocate muat bersama model training di satu 4090 24GB.
        use_vllm=use_vllm,
        vllm_mode=rlvr_cfg.get("vllm_mode", "colocate"),
        vllm_gpu_memory_utilization=rlvr_cfg.get("vllm_gpu_memory_utilization", 0.3),
        vllm_enable_sleep_mode=rlvr_cfg.get("vllm_enable_sleep_mode", False),
        vllm_max_model_length=rlvr_cfg.get("vllm_max_model_length"),
    )

    # Model sudah punya adapter SFT (trainable) -> jangan beri peft_config lagi.
    trainer = GRPOTrainer(
        model=model,
        args=grpo_config,
        reward_funcs=[reward_fn_wrapped],
        train_dataset=train_ds,
        processing_class=tokenizer,
    )

    trainer.train(resume_from_checkpoint=resume_from)

    final_path = os.path.join(rlvr_cfg["output_dir"], "final")
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)
    logger.info(f"RLVR done. Model saved to {final_path}")
    return final_path
