"""
RLVR ABLATION (run R1/R2/R3) — TERPISAH dari rlvr.py (yang = R0, jangan disentuh).

Beda dari R0:
  - reward ADITIF (orlib/reward/additive.py), bukan L0-L6.
  - soal latih: SELURUH pool (bukan 708 tersaring).
  - KL: beta dari config (R1=0; R2/R3=partial KL via subclass, ditambah nanti).

Reuse dari rlvr.py (utilitas low-level, bukan logika reward): _load_policy_model,
load_resocratic, build_rlvr_hf_dataset, apply_vllm_lora_patch.

Diagnostik wajib (di-log ke JSONL): status breakdown, gradient-group %, exec-rate.
"""
import json
import os
from collections import Counter

import torch
from trl import GRPOConfig, GRPOTrainer

from ..data.dataset import load_resocratic, build_rlvr_hf_dataset
from ..reward.additive import AdditiveRewardFunction, AdditiveRewardConfig
from .rlvr import _load_policy_model
from ..utils.logger import get_logger

logger = get_logger("rlvr_ablation")


def _load_base_fresh_lora(cfg: dict):
    """RL-from-base (à la SIRL, TANPA SFT): base 4-bit + LoRA BARU (trainable).
    Beda dari _load_policy_model yang memuat adapter SFT. Return (model, tokenizer)."""
    import torch as _t
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=_t.bfloat16,
                             bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(
        cfg["model"]["name"], quantization_config=bnb,
        device_map="auto", trust_remote_code=True)
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    lc = cfg["lora"]
    lora_cfg = LoraConfig(r=lc["r"], lora_alpha=lc["lora_alpha"],
                          use_rslora=lc.get("use_rslora", True),
                          target_modules=lc["target_modules"],
                          lora_dropout=lc.get("lora_dropout", 0.05),
                          bias=lc.get("bias", "none"), task_type="CAUSAL_LM")
    model = get_peft_model(base, lora_cfg)
    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"], trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    logger.info("RL-FROM-BASE: base 4-bit + LoRA BARU (tanpa adapter SFT)")
    return model, tok


def build_additive_reward(cfg: dict) -> AdditiveRewardFunction:
    r = cfg["reward_additive"]
    ac = AdditiveRewardConfig(
        w_format=r.get("w_format", 0.5),
        w_exec=r.get("w_exec", 1.0),
        w_accur=r.get("w_accur", 2.0),
        w_bonus=r.get("w_bonus", 1.0),
        use_bonus=r.get("use_bonus", False),
    )
    return AdditiveRewardFunction(ac, timeout=cfg["reward"]["timeout_seconds"],
                                  workers=r.get("workers", 8))


def additive_reward_wrapper(reward_fn: AdditiveRewardFunction, diag_path: str, n_gen: int):
    """Wrap ke interface TRL + log diagnostik per putaran generasi."""
    state = {"step": 0}

    def reward_function(prompts, completions, ground_truth=None,
                        reference_formula=None, **kwargs):
        n = len(completions)
        if ground_truth is None:
            ground_truth = [None] * n
        if reference_formula is None:
            reference_formula = [None] * n

        rewards, statuses, comps = reward_fn(completions, ground_truth, reference_formula)

        # ---- diagnostik ----
        # grup = blok num_generations berturut-turut (satu prompt).
        grad_groups = 0
        n_groups = 0
        for i in range(0, n, n_gen):
            grp = rewards[i:i + n_gen]
            if len(grp) < 1:
                continue
            n_groups += 1
            if len(set(round(x, 4) for x in grp)) > 1:
                grad_groups += 1
        executed = sum(1 for c in comps if c["exec"] > 0)
        correct = sum(1 for c in comps if c["accur"] > 0)
        bonus = sum(1 for c in comps if c["bonus"] > 0)
        rec = {
            "step": state["step"],
            "n": n,
            "status": dict(Counter(statuses)),
            "grad_groups": grad_groups, "n_groups": n_groups,
            "grad_group_pct": round(100 * grad_groups / max(n_groups, 1), 1),
            "exec_rate": round(100 * executed / n, 1),
            "correct_rate": round(100 * correct / n, 1),
            "bonus_rate": round(100 * bonus / n, 1),
            "reward_mean": round(sum(rewards) / n, 3),
        }
        with open(diag_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(f"[diag] step~{state['step']} grad-group={rec['grad_group_pct']}% "
                    f"exec={rec['exec_rate']}% correct={rec['correct_rate']}% "
                    f"status={rec['status']}")
        state["step"] += 1
        return rewards

    reward_function.__name__ = "additive_reward"
    return reward_function


def structure_reward_wrapper(reward_fn, diag_path: str, n_gen: int):
    """Wrap StructureRewardFunction (SIRL-style) ke interface TRL + diagnostik.
    Butuh kolom dataset `reference_code` (diteruskan TRL sbg kwarg)."""
    state = {"step": 0}

    def reward_function(prompts, completions, reference_code=None, **kwargs):
        n = len(completions)
        if reference_code is None:
            reference_code = [None] * n
        rewards, comps = reward_fn(completions, reference_code)

        grad_groups = n_groups = 0
        for i in range(0, n, n_gen):
            grp = rewards[i:i + n_gen]
            if not grp:
                continue
            n_groups += 1
            if len(set(round(x, 4) for x in grp)) > 1:
                grad_groups += 1
        import statistics as _st
        rec = {
            "step": state["step"], "n": n,
            "grad_groups": grad_groups, "n_groups": n_groups,
            "grad_group_pct": round(100 * grad_groups / max(n_groups, 1), 1),
            "R_exec": round(_st.mean(c["R_exec"] for c in comps), 3),
            "R_var": round(_st.mean(c["R_var"] for c in comps), 3),
            "R_obj": round(_st.mean(c["R_obj"] for c in comps), 3),
            "R_con": round(_st.mean(c["R_con"] for c in comps), 3),
            "reward_mean": round(sum(rewards) / n, 3),
        }
        with open(diag_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(f"[diag-struct] step~{state['step']} grad-group={rec['grad_group_pct']}% "
                    f"R_exec={rec['R_exec']} R_var={rec['R_var']} R_obj={rec['R_obj']} "
                    f"R_con={rec['R_con']} reward={rec['reward_mean']}")
        state["step"] += 1
        return rewards

    reward_function.__name__ = "structure_reward"
    return reward_function


def tiered_reward_wrapper(reward_fn, diag_path: str, n_gen: int):
    """Wrap TieredRewardFunction ke interface TRL + diagnostik. Butuh kolom dataset
    `ground_truth` DAN `reference_code` (diteruskan TRL sbg kwarg)."""
    state = {"step": 0}

    def reward_function(prompts, completions, ground_truth=None,
                        reference_code=None, **kwargs):
        n = len(completions)
        if ground_truth is None:
            ground_truth = [None] * n
        if reference_code is None:
            reference_code = [None] * n
        rewards, comps = reward_fn(completions, ground_truth, reference_code)

        grad_groups = n_groups = 0
        for i in range(0, n, n_gen):
            grp = rewards[i:i + n_gen]
            if not grp:
                continue
            n_groups += 1
            if len(set(round(x, 4) for x in grp)) > 1:
                grad_groups += 1
        import statistics as _st
        rec = {
            "step": state["step"], "n": n,
            "grad_groups": grad_groups, "n_groups": n_groups,
            "grad_group_pct": round(100 * grad_groups / max(n_groups, 1), 1),
            "tier_mean": round(_st.mean(c["tier"] for c in comps), 3),
            "R_value": round(_st.mean(c["R_value"] for c in comps), 3),
            "R_exec": round(_st.mean(c["R_exec"] for c in comps), 3),
            "R_struct": round(_st.mean(c["R_struct"] for c in comps), 3),
            "R_con": round(_st.mean(c["R_con"] for c in comps), 3),
            "reward_mean": round(sum(rewards) / n, 3),
        }
        with open(diag_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(f"[diag-tiered] step~{state['step']} grad-group={rec['grad_group_pct']}% "
                    f"tier={rec['tier_mean']} R_value={rec['R_value']} "
                    f"R_struct={rec['R_struct']} reward={rec['reward_mean']}")
        state["step"] += 1
        return rewards

    reward_function.__name__ = "tiered_reward"
    return reward_function


def gated_reward_wrapper(reward_fn, diag_path: str, n_gen: int):
    """Wrap GatedRewardFunction ke interface TRL + diagnostik. Butuh kolom dataset
    `ground_truth` DAN `reference_code`."""
    state = {"step": 0}

    def reward_function(prompts, completions, ground_truth=None,
                        reference_code=None, **kwargs):
        n = len(completions)
        if ground_truth is None:
            ground_truth = [None] * n
        if reference_code is None:
            reference_code = [None] * n
        rewards, comps = reward_fn(completions, ground_truth, reference_code)

        grad_groups = n_groups = 0
        for i in range(0, n, n_gen):
            grp = rewards[i:i + n_gen]
            if not grp:
                continue
            n_groups += 1
            if len(set(round(x, 4) for x in grp)) > 1:
                grad_groups += 1
        import statistics as _st
        rec = {
            "step": state["step"], "n": n,
            "grad_groups": grad_groups, "n_groups": n_groups,
            "grad_group_pct": round(100 * grad_groups / max(n_groups, 1), 1),
            "frac_correct": round(_st.mean(1.0 if c["tier"] == 3 else 0.0 for c in comps), 3),
            "R_struct": round(_st.mean(c["R_struct"] for c in comps), 3),
            "R_value": round(_st.mean(c["R_value"] for c in comps), 3),
            "reward_mean": round(sum(rewards) / n, 3),
        }
        with open(diag_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        # dump PER-ROLLOUT (analisis konsistensi + dekomposisi R_con in-distribution).
        # Reward wrapper = satu-satunya tempat completion G=8 + reference tersedia.
        roll_path = os.path.join(os.path.dirname(diag_path) or ".", "rollouts.jsonl")
        try:
            with open(roll_path, "a") as rf:
                for j, (cp, c) in enumerate(zip(completions, comps)):
                    rf.write(json.dumps({
                        "step": state["step"], "i": j, "group": j // n_gen,
                        "reward": rewards[j], "tier": c.get("tier"), "status": c.get("status"),
                        "objval": c.get("objval"), "R_struct": c.get("R_struct"),
                        "R_var": c.get("R_var"), "R_obj": c.get("R_obj"), "R_con": c.get("R_con"),
                        "gt": ground_truth[j], "completion": cp, "reference_code": reference_code[j],
                    }) + "\n")
        except Exception as _e:
            logger.warning(f"[gated] rollout dump gagal: {_e}")
        logger.info(f"[diag-gated] step~{state['step']} grad-group={rec['grad_group_pct']}% "
                    f"correct={rec['frac_correct']} R_struct={rec['R_struct']} "
                    f"reward={rec['reward_mean']}")
        state["step"] += 1
        return rewards

    reward_function.__name__ = "gated_reward"
    return reward_function


def component_reward_wrapper(reward_fn, diag_path: str, n_gen: int):
    """Reward gated + TELEMETRY per-komponen (var/obj/topology/coef/rhs) di diagnostics
    + dump per-rollout. Metode 2.7 — supaya KETAHUAN komponen mana gagal & bergerak."""
    state = {"step": 0}

    def reward_function(prompts, completions, ground_truth=None, reference_code=None, **kwargs):
        n = len(completions)
        if ground_truth is None:
            ground_truth = [None] * n
        if reference_code is None:
            reference_code = [None] * n
        rewards, comps = reward_fn(completions, ground_truth, reference_code)
        grad_groups = n_groups = 0
        for i in range(0, n, n_gen):
            grp = rewards[i:i + n_gen]
            if not grp:
                continue
            n_groups += 1
            if len(set(round(x, 4) for x in grp)) > 1:
                grad_groups += 1
        import statistics as _st
        m = lambda k: round(_st.mean(c[k] for c in comps), 3)
        rec = {"step": state["step"], "n": n,
               "grad_group_pct": round(100 * grad_groups / max(n_groups, 1), 1),
               "frac_correct": m("R_value"), "reward_mean": round(sum(rewards) / n, 3),
               "R_var": m("R_var"), "R_obj": m("R_obj"), "R_con": m("R_con"),
               "R_topology": m("R_topology"), "R_coef": m("R_coef"), "R_rhs": m("R_rhs")}
        with open(diag_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        roll_path = os.path.join(os.path.dirname(diag_path) or ".", "rollouts.jsonl")
        try:
            with open(roll_path, "a") as rf:
                for j, (cp, c) in enumerate(zip(completions, comps)):
                    rf.write(json.dumps({"step": state["step"], "i": j, "group": j // n_gen,
                                         "reward": rewards[j], **{k: c.get(k) for k in
                                         ("tier", "status", "objval", "rel_err", "R_var", "R_obj",
                                          "R_topology", "R_coef", "R_rhs")},
                                         "gt": ground_truth[j], "completion": cp,
                                         "reference_code": reference_code[j]}) + "\n")
        except Exception as _e:
            logger.warning(f"[component] rollout dump gagal: {_e}")
        logger.info(f"[diag-component] step~{state['step']} grad={rec['grad_group_pct']}% "
                    f"correct={rec['frac_correct']} | R_var={rec['R_var']} R_obj={rec['R_obj']} "
                    f"topo={rec['R_topology']} coef={rec['R_coef']} rhs={rec['R_rhs']}")
        state["step"] += 1
        return rewards

    reward_function.__name__ = "component_reward"
    return reward_function


def graded_value_reward_wrapper(reward_fn, diag_path: str, n_gen: int):
    """Wrap GradedValueRewardFunction ke interface TRL + diagnostik. Butuh kolom
    dataset `ground_truth`."""
    state = {"step": 0}

    def reward_function(prompts, completions, ground_truth=None, **kwargs):
        n = len(completions)
        if ground_truth is None:
            ground_truth = [None] * n
        rewards, comps = reward_fn(completions, ground_truth)

        grad_groups = n_groups = 0
        for i in range(0, n, n_gen):
            grp = rewards[i:i + n_gen]
            if not grp:
                continue
            n_groups += 1
            if len(set(round(x, 4) for x in grp)) > 1:
                grad_groups += 1
        import statistics as _st
        execd = sum(1 for c in comps if c["status"] in
                    ("infeasible", "unbounded", "wrong_value", "correct", "correct_formula"))
        rels = [c["rel_err"] for c in comps if c.get("rel_err") is not None]
        rec = {
            "step": state["step"], "n": n,
            "grad_groups": grad_groups, "n_groups": n_groups,
            "grad_group_pct": round(100 * grad_groups / max(n_groups, 1), 1),
            "R_exec": round(execd / n, 3),
            "rel_err_mean": round(_st.mean(rels), 4) if rels else None,
            "reward_mean": round(sum(rewards) / n, 3),
        }
        with open(diag_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(f"[diag-graded] step~{state['step']} grad-group={rec['grad_group_pct']}% "
                    f"R_exec={rec['R_exec']} rel_err={rec['rel_err_mean']} "
                    f"reward={rec['reward_mean']}")
        state["step"] += 1
        return rewards

    reward_function.__name__ = "graded_value_reward"
    return reward_function


def run_rlvr_ablation(cfg: dict, sft_checkpoint: str = None, resume_from: str = None):
    logger.info("=== RLVR ABLATION ===")
    if cfg["rlvr"].get("from_base", False):
        # RL-from-base (SIRL-style, tanpa SFT): LoRA baru di base.
        model, tokenizer = _load_base_fresh_lora(cfg)
    else:
        checkpoint = sft_checkpoint or cfg["rlvr"]["sft_checkpoint"]
        model, tokenizer = _load_policy_model(cfg, checkpoint)

    # Prompt tersaring (sama seperti R0) supaya tiap langkah bergradien -> GPU tak
    # terbuang, dan perbandingan R1-vs-R0 bersih (hanya reward/KL yang beda).
    # Kosongkan prompt_path -> jatuh ke full pool (banyak langkah gradien-nol).
    prompt_path = cfg["rlvr"].get("prompt_path")
    if prompt_path:
        train_data = load_resocratic(prompt_path)
        logger.info(f"soal latih: {len(train_data)} TERSARING dari {prompt_path}")
    else:
        data = load_resocratic(cfg["data"]["resocratic_path"])
        n_train = int(len(data) * cfg["data"]["train_split"])
        train_data = data[:n_train]
        logger.warning(f"soal latih: {len(train_data)} FULL POOL (banyak langkah gradien-nol)")
    train_ds = build_rlvr_hf_dataset(train_data)

    rlvr_cfg = cfg["rlvr"]
    os.makedirs(rlvr_cfg["output_dir"], exist_ok=True)
    diag_path = os.path.join(rlvr_cfg["output_dir"], "diagnostics.jsonl")

    n_gen = rlvr_cfg["num_generations"]
    reward_type = cfg.get("reward_type", "additive")
    if reward_type == "structure":
        from ..reward.structure import StructureRewardFunction
        sc = cfg.get("reward_structure", {})
        reward_fn = StructureRewardFunction(
            w_exec=sc.get("w_exec", 1.0), w_var=sc.get("w_var", 1.0),
            w_obj=sc.get("w_obj", 1.0), w_con=sc.get("w_con", 1.0),
            named=sc.get("named", False), normalize=sc.get("normalize", True))
        reward_wrapped = structure_reward_wrapper(reward_fn, diag_path, n_gen)
        logger.info(f"reward = STRUCTURE (SIRL-style) {sc}")
    elif reward_type == "tiered":
        from ..reward.combined import TieredRewardFunction
        to = cfg.get("reward", {}).get("timeout_seconds", 10)
        reward_fn = TieredRewardFunction(timeout=to)
        reward_wrapped = tiered_reward_wrapper(reward_fn, diag_path, n_gen)
        logger.info(f"reward = TIERED (ladder+struct-shape, timeout={to}, TANPA koef tuned)")
    elif reward_type == "component":
        from ..reward.combined import ComponentRewardFunction
        to = cfg.get("reward", {}).get("timeout_seconds", 10)
        eps = cfg.get("reward", {}).get("gated_epsilon", 0.15)
        reward_fn = ComponentRewardFunction(timeout=to, epsilon=eps)
        reward_wrapped = component_reward_wrapper(reward_fn, diag_path, n_gen)
        logger.info(f"reward = COMPONENT (gated + telemetry var/obj/topo/coef/rhs, eps={eps})")
    elif reward_type == "gated":
        from ..reward.combined import GatedRewardFunction
        to = cfg.get("reward", {}).get("timeout_seconds", 10)
        eps = cfg.get("reward", {}).get("gated_epsilon", 0.15)
        reward_fn = GatedRewardFunction(timeout=to, epsilon=eps)
        reward_wrapped = gated_reward_wrapper(reward_fn, diag_path, n_gen)
        logger.info(f"reward = GATED (correct?1:eps*R_struct, eps={eps}, timeout={to})")
    elif reward_type == "graded_value":
        from ..reward.combined import GradedValueRewardFunction
        to = cfg.get("reward", {}).get("timeout_seconds", 10)
        reward_fn = GradedValueRewardFunction(timeout=to)
        reward_wrapped = graded_value_reward_wrapper(reward_fn, diag_path, n_gen)
        logger.info(f"reward = GRADED_VALUE (rel-err proximity, parameter-free, timeout={to})")
    else:
        reward_fn = build_additive_reward(cfg)
        reward_wrapped = additive_reward_wrapper(reward_fn, diag_path, n_gen)

    max_completion = rlvr_cfg.get("max_completion_length", cfg["evaluation"]["max_new_tokens"])
    gen_batch = rlvr_cfg["per_device_batch_size"] * rlvr_cfg["gradient_accumulation_steps"]
    if gen_batch % n_gen != 0:
        raise ValueError(f"generation_batch_size ({gen_batch}) tak habis dibagi num_generations ({n_gen}).")

    beta = rlvr_cfg.get("beta", 0.0)
    prompt_src = prompt_path if prompt_path else "FULL POOL"
    logger.info(f"beta (KL) = {beta}  | reward_type = {reward_type} | prompt = {prompt_src}")

    # tambalan adapter-only WAJIB utk QLoRA + vLLM (sama seperti R0)
    use_vllm = rlvr_cfg.get("use_vllm", False)
    if use_vllm:
        import bitsandbytes as bnb
        if any(isinstance(m, bnb.nn.Linear4bit) for _, m in model.named_modules()):
            from .vllm_lora_patch import apply_vllm_lora_patch
            apply_vllm_lora_patch(max_lora_rank=cfg["lora"]["r"])

    grpo_config = GRPOConfig(
        output_dir=rlvr_cfg["output_dir"],
        seed=rlvr_cfg.get("seed", 42),          # ubah per run untuk uji variasi seed
        data_seed=rlvr_cfg.get("seed", 42),     # samakan agar shuffling prompt ikut berubah per seed
        max_steps=rlvr_cfg["num_steps"],
        per_device_train_batch_size=rlvr_cfg["per_device_batch_size"],
        gradient_accumulation_steps=rlvr_cfg["gradient_accumulation_steps"],
        learning_rate=rlvr_cfg["learning_rate"],
        num_generations=n_gen,
        temperature=rlvr_cfg["temperature"],
        max_completion_length=max_completion,
        save_steps=rlvr_cfg["save_steps"],
        logging_steps=rlvr_cfg["logging_steps"],
        bf16=True,
        gradient_checkpointing=True,
        report_to="none",
        beta=beta,
        use_vllm=use_vllm,
        vllm_mode=rlvr_cfg.get("vllm_mode", "colocate"),
        vllm_gpu_memory_utilization=rlvr_cfg.get("vllm_gpu_memory_utilization", 0.4),
        vllm_enable_sleep_mode=rlvr_cfg.get("vllm_enable_sleep_mode", False),
        vllm_max_model_length=rlvr_cfg.get("vllm_max_model_length"),
    )

    trainer = GRPOTrainer(
        model=model,
        args=grpo_config,
        reward_funcs=[reward_wrapped],
        train_dataset=train_ds,
        processing_class=tokenizer,
    )
    trainer.train(resume_from_checkpoint=resume_from)

    final_path = os.path.join(rlvr_cfg["output_dir"], "final")
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)
    logger.info(f"ABLATION done -> {final_path}")
    return final_path
