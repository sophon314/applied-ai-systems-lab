"""Production QLoRA (4-bit NF4 + LoRA) Fine-Tuning Script (Run on Free Colab T4 / RunPod GPU).

Why QLoRA instead of Full Fine-Tuning?
- Full fine-tuning a 7B model updates all 7,000,000,000 weights (~60+ GB VRAM).
- QLoRA freezes the base model quantized to 4-bit NormalFloat (NF4, ~4.5 GB VRAM)
  and trains tiny low-rank adapter matrices (A x B) injected into attention & MLP
  layers — typically <1% of parameters (~40 MB adapter file!), fitting cleanly on a
  single free 16 GB Colab T4 GPU and training in ~5-10 minutes.

How to run on Google Colab (T4 GPU) or any CUDA GPU box:
  pip install "unsloth[colab-new]" trl datasets accelerate bitsandbytes
  python qlora_train.py --train data/finetune/train.jsonl --eval data/finetune/eval.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="QLoRA SFT training for UAE Maintenance Triage")
    p.add_argument("--base-model", default="unsloth/Qwen2.5-7B-Instruct-bnb-4bit")
    p.add_argument("--train", default="data/finetune/train.jsonl")
    p.add_argument("--eval", default="data/finetune/eval.jsonl")
    p.add_argument("--output-dir", default="outputs/al_noor_triage_lora")
    # --- The 4 Core LoRA Hyperparameters Every AI/ML Architect Should Know ---
    p.add_argument("--lora-r", type=int, default=16, help="Rank of adapter matrices (8-32 typical; higher = more capacity + overfitting risk)")
    p.add_argument("--lora-alpha", type=int, default=32, help="Scaling factor (rule of thumb: 2x lora_r)")
    p.add_argument("--epochs", type=int, default=3, help="2-4 epochs typical for SFT; watch eval_loss for overfitting!")
    p.add_argument("--lr", type=float, default=2e-4, help="Standard QLoRA learning rate (1e-4 to 3e-4)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    try:
        from datasets import load_dataset
        from trl import SFTConfig, SFTTrainer
        from unsloth import FastLanguageModel
    except ImportError as exc:
        raise SystemExit(
            "QLoRA training requires a CUDA GPU with `unsloth`, `trl`, and `datasets`.\n"
            "Upload this script + data/finetune/{train,eval}.jsonl to a free Google Colab T4 GPU\n"
            "and run:\n"
            '  pip install "unsloth[colab-new]" trl datasets\n'
            f"  python qlora_train.py --train {args.train} --eval {args.eval}"
        ) from exc

    # 1. Load frozen 4-bit NF4 base model (~4.5 GB VRAM for 7B params)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=2048,
        dtype=None,          # Auto-selects bf16 (Ampere+) or fp16 (T4)
        load_in_4bit=True,   # QLoRA 4-bit NormalFloat quantization
    )

    # 2. Inject trainable LoRA adapters into all attention & MLP linear projections
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",   # Attention projections
            "gate_proj", "up_proj", "down_proj",      # Feed-forward MLP projections
        ],
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    # 3. Load our curated ChatML JSONL train & held-out eval splits
    ds = load_dataset("json", data_files={"train": args.train, "eval": args.eval})

    def format_chat(batch: dict) -> dict:
        texts = [
            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            for msgs in batch["messages"]
        ]
        return {"text": texts}

    ds = ds.map(format_chat, batched=True)

    # 4. Supervised Fine-Tuning (SFT) with per-epoch eval_loss monitoring
    # Overfitting check: if train_loss keeps falling while eval_loss rises, stop early!
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds["train"],
        eval_dataset=ds["eval"],
        args=SFTConfig(
            output_dir=args.output_dir,
            dataset_text_field="text",
            max_seq_length=2048,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,  # Effective batch size = 8
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.1,
            logging_steps=5,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            report_to="none",
        ),
    )

    trainer.train()

    # 5. Save tiny LoRA adapter (~40-80 MB) — ready for vLLM LoRA serving or Ollama GGUF export!
    out = Path(args.output_dir) / "adapter"
    model.save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))
    print(f"Saved LoRA adapter to {out}. Next: benchmark against held-out eval.jsonl!")


if __name__ == "__main__":
    main()
