"""
Smoke-test SFT: validasi loop end-to-end di GPU dengan subset kecil + sedikit
langkah. TIDAK untuk training betulan -- hanya membuktikan model load (4-bit
QLoRA), tokenisasi, forward/backward, dan penyimpanan checkpoint bekerja.

Usage: .venv/bin/python 02_sft/smoke_sft.py
"""
import yaml
import os
from transformers import TrainingArguments, Trainer, DataCollatorForSeq2Seq
from orlib.training.sft import load_model_and_tokenizer
from orlib.data.dataset import load_resocratic, ReSocraticDataset
from orlib.utils.logger import get_logger

logger = get_logger("smoke_sft")

N_SAMPLES = 32
MAX_STEPS = 3


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    # seq pendek agar cepat & hemat VRAM saat smoke
    cfg["model"]["max_seq_length"] = 1024

    logger.info("Loading model (4-bit QLoRA)...")
    model, tokenizer = load_model_and_tokenizer(cfg)

    data = load_resocratic(cfg["data"]["resocratic_path"])[:N_SAMPLES]
    ds = ReSocraticDataset(data, tokenizer, cfg["model"]["max_seq_length"])
    logger.info(f"Smoke dataset: {len(ds)} samples")

    # cek satu contoh ter-tokenisasi
    ex = ds[0]
    n_masked = sum(1 for x in ex["labels"] if x == -100)
    logger.info(f"example: len={len(ex['input_ids'])} | masked(prompt) labels={n_masked}")

    args = TrainingArguments(
        output_dir="./checkpoints/_smoke",
        max_steps=MAX_STEPS,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=2e-5,
        logging_steps=1,
        save_steps=MAX_STEPS,
        save_strategy="steps",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer, padding=True, pad_to_multiple_of=8, label_pad_token_id=-100
        ),
    )
    logger.info("Running %d training steps...", MAX_STEPS)
    trainer.train()
    trainer.save_model("./checkpoints/_smoke/final")
    logger.info("SMOKE SFT OK -- loop, loss, dan save checkpoint bekerja.")


if __name__ == "__main__":
    main()
