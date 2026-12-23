"""Stage 1: Supervised Fine-Tuning dengan ReSocratic-29k."""
import os
import torch
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    TrainingArguments, Trainer, DataCollatorForSeq2Seq,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from ..data.dataset import load_resocratic, ReSocraticDataset
from ..utils.logger import get_logger

logger = get_logger("sft")


def load_model_and_tokenizer(cfg: dict):
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=cfg["quantization"]["load_in_4bit"],
        bnb_4bit_quant_type=cfg["quantization"]["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=cfg["quantization"]["bnb_4bit_use_double_quant"],
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"]["name"],
        quantization_config=bnb_cfg,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True
    )

    lora_cfg = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["lora_alpha"],
        use_rslora=cfg["lora"]["use_rslora"],
        target_modules=cfg["lora"]["target_modules"],
        lora_dropout=cfg["lora"]["lora_dropout"],
        bias=cfg["lora"]["bias"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model"]["name"], trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def run_sft(cfg: dict, resume_from: str = None):
    logger.info("=== Stage 1: SFT ===")

    model, tokenizer = load_model_and_tokenizer(cfg)

    # Load & split data
    data = load_resocratic(cfg["data"]["resocratic_path"])
    n_train = int(len(data) * cfg["data"]["train_split"])
    train_data = data[:n_train]
    val_data = data[n_train:]

    train_ds = ReSocraticDataset(train_data, tokenizer,
                                 cfg["model"]["max_seq_length"])
    val_ds = ReSocraticDataset(val_data, tokenizer,
                               cfg["model"]["max_seq_length"])
    logger.info(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    sft_cfg = cfg["sft"]
    training_args = TrainingArguments(
        output_dir=sft_cfg["output_dir"],
        num_train_epochs=sft_cfg["num_epochs"],
        per_device_train_batch_size=sft_cfg["per_device_batch_size"],
        per_device_eval_batch_size=1,   # HF default=8 -> OOM saat eval di seq 4096
        prediction_loss_only=True,      # jangan kumpulkan logits (vocab 152k) -> hemat VRAM besar
        eval_accumulation_steps=1,
        gradient_accumulation_steps=sft_cfg["gradient_accumulation_steps"],
        learning_rate=sft_cfg["learning_rate"],
        warmup_ratio=sft_cfg["warmup_ratio"],
        save_steps=sft_cfg["save_steps"],
        eval_steps=sft_cfg["eval_steps"],
        logging_steps=sft_cfg["logging_steps"],
        eval_strategy="steps",          # transformers >= 4.46 (was evaluation_strategy)
        save_strategy="steps",
        save_total_limit=3,
        load_best_model_at_end=True,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer, padding=True, pad_to_multiple_of=8, label_pad_token_id=-100
        ),
    )

    trainer.train(resume_from_checkpoint=resume_from)

    # Save final adapter
    final_path = os.path.join(sft_cfg["output_dir"], "final")
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)
    logger.info(f"SFT done. Model saved to {final_path}")
    return final_path
