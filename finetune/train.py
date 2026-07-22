"""Training pipeline for fine-tuning a small LLM using LoRA (PEFT).

This is a lightweight script that loads a JSONL dataset prepared by
`prepare_dataset.py` (records with `input` and `output` fields), tokenizes
them using a specified Hugging Face model/tokenizer, and fine-tunes the model
with PEFT (LoRA) using the Transformers `Trainer` API.

This script is intended as a starting point. Training large models requires
GPU(s), appropriate bitsandbytes support, and careful hyperparameter tuning.

Usage (example):
  python3 -m pip install -r requirements-finetune.txt
  python3 -m finetune.train \
      --data finetune/dataset/newsletter.jsonl \
      --output_dir finetune/models/newsletter-lora \
      --model_name_or_path facebook/opt-125m \
      --per_device_train_batch_size 8 \
      --num_train_epochs 3

Notes:
 - `--use_bnb` is retained for CLI compatibility but currently has no effect.
 - This script uses PEFT's `get_peft_model` to attach LoRA adapters.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


@dataclass
class DataCollatorForCausalLM:
    """Pad causal-LM examples while preserving prompt-masked labels."""

    tokenizer: AutoTokenizer

    def __call__(
        self, features: list[dict[str, list[int]]]
    ) -> dict[str, torch.Tensor]:
        """Right-pad a batch and return tensors accepted by ``Trainer``."""
        input_ids = [feature["input_ids"] for feature in features]
        labels = [feature["labels"] for feature in features]

        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id

        # Pad only to the longest sequence in this batch to limit wasted memory.
        max_len = max(len(x) for x in input_ids)

        padded_input_ids = []
        attention_masks = []
        padded_labels = []
        for ids, label_ids in zip(input_ids, labels):
            seq_len = len(ids)
            pad_len = max_len - seq_len
            padded_input_ids.append(ids + [pad_token_id] * pad_len)
            attention_masks.append([1] * seq_len + [0] * pad_len)

            # Labels can be shorter for prompt-only or truncated targets.
            label_pad_len = max_len - len(label_ids)
            padded_label_ids = label_ids + [pad_token_id] * label_pad_len
            padded_labels.append(padded_label_ids)

        # Trainer/model calls expect dense integer tensors.
        input_ids_tensor = torch.tensor(padded_input_ids, dtype=torch.long)
        attention_mask_tensor = torch.tensor(attention_masks, dtype=torch.long)
        labels_tensor = torch.tensor(padded_labels, dtype=torch.long)

        # PyTorch cross-entropy ignores -100, preventing padding from adding loss.
        labels_tensor[labels_tensor == pad_token_id] = -100

        return {
            "input_ids": input_ids_tensor,
            "attention_mask": attention_mask_tensor,
            "labels": labels_tensor,
        }


def load_jsonl(path: str) -> Dataset:
    """Load the training split from a JSONL file."""
    return load_dataset("json", data_files={"train": path}, split="train")


def make_prompt(example: dict[str, str]) -> str:
    """Return the prompt field from one prepared training example."""
    return example["input"]


def preprocess(
    examples: dict[str, list[str]],
    tokenizer: AutoTokenizer,
    max_length: int = 1024,
) -> dict[str, list[list[int]]]:
    """Tokenize prompts and targets, masking prompt tokens from the loss."""
    inputs = examples["input"]
    targets = examples["output"]

    batch_input_ids = []
    batch_labels = []
    for prompt, target in zip(inputs, targets):
        # Separate tokenization lets us mask the exact prompt span in labels.
        prompt_ids = tokenizer(
            prompt,
            truncation=True,
            padding=False,
            max_length=max_length,
        ).get("input_ids", [])

        # Let the target occupy only the context window left by the prompt.
        remaining = max_length - len(prompt_ids)
        if remaining <= 0:
            # A full-length prompt has no target tokens and therefore no loss.
            prompt_ids = prompt_ids[: max_length]
            target_ids = []
        else:
            target_ids = tokenizer(
                target,
                truncation=True,
                padding=False,
                max_length=remaining,
            ).get("input_ids", [])

        input_ids = prompt_ids + target_ids

        # Loss is computed only for the desired response, not the source prompt.
        labels = [-100] * len(prompt_ids) + target_ids.copy()

        batch_input_ids.append(input_ids)
        batch_labels.append(labels)

    return {"input_ids": batch_input_ids, "labels": batch_labels}


def main() -> None:
    """Run LoRA fine-tuning or the existing tokenization smoke check."""
    parser = argparse.ArgumentParser(
        description="Fine-tune a causal language model with LoRA adapters."
    )
    parser.add_argument("--data", required=True, help="Path to JSONL dataset")
    parser.add_argument("--output_dir")
    parser.add_argument("--model_name_or_path", default="facebook/opt-1.3b")
    parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument(
        "--use_bnb",
        action="store_true",
        help="Reserved compatibility flag; model loading is currently unchanged",
    )
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=float, default=16)
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Tokenize and collate a few examples, then exit",
    )
    args = parser.parse_args()

    # Allow running with --dry_run without specifying --output_dir
    if not args.dry_run and not args.output_dir:
        parser.error("--output_dir is required unless --dry_run is set")

    ds = load_jsonl(args.data)
    print(f"Loaded {len(ds)} examples")

    # Keep the seeded split stable so repeated runs use the same examples.
    ds = ds.train_test_split(test_size=0.1, seed=42)
    train_ds = ds["train"]
    eval_ds = ds["test"]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token

    # Match model precision to the original CUDA/CPU execution behavior.
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        low_cpu_mem_usage=True,
    )

    # LoRA freezes base weights and trains compact adapter matrices.
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
    )
    model = get_peft_model(model, peft_config)

    tokenized_train = train_ds.map(
        lambda examples: preprocess(examples, tokenizer),
        batched=True,
        remove_columns=train_ds.column_names,
    )
    tokenized_eval = eval_ds.map(
        lambda examples: preprocess(examples, tokenizer),
        batched=True,
        remove_columns=eval_ds.column_names,
    )

    data_collator = DataCollatorForCausalLM(tokenizer)

    if args.dry_run:
        # Surface tensor shapes and label masking without entering Trainer.train.
        # Model loading above is intentionally preserved for compatibility.
        n = min(3, len(train_ds))
        sample = train_ds.select(range(n))
        batch = {"input": sample["input"], "output": sample["output"]}
        pre = preprocess(batch, tokenizer)
        features = [
            {"input_ids": input_ids, "labels": labels}
            for input_ids, labels in zip(pre["input_ids"], pre["labels"])
        ]
        collated = data_collator(features)
        print("Dry-run collated batch shapes:")
        print("  input_ids:", getattr(collated.get("input_ids"), "shape", None))
        print("  attention_mask:", getattr(collated.get("attention_mask"), "shape", None))
        print("  labels:", getattr(collated.get("labels"), "shape", None))
        # Show a small sample of the labels to verify -100 prompt masking.
        labels = collated.get("labels")
        if labels is not None:
            print("  sample labels row 0 (first 60 tokens):", labels[0][:60].tolist())
        print("Dry-run complete — exiting.")
        return

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        fp16=torch.cuda.is_available(),
        save_total_limit=3,
        remove_unused_columns=False,
        logging_steps=10,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        # Keep reporting local; this workflow exports a simple loss plot instead.
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    trainer.train()

    # Evaluate and save metrics.
    eval_metrics = trainer.evaluate()

    # Perplexity is the exponential of mean evaluation cross-entropy.
    perplexity = (
        math.exp(eval_metrics["eval_loss"])
        if "eval_loss" in eval_metrics
        else None
    )
    results = {"eval_metrics": eval_metrics, "perplexity": perplexity}
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(args.output_dir) / "eval_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Save adapter weights and the tokenizer needed to reproduce preprocessing.
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    # Plotting is optional; training artifacts remain usable if matplotlib is
    # unavailable or the recorded log history has no loss values.
    try:
        import matplotlib.pyplot as plt

        steps = [
            entry.get("step")
            for entry in trainer.state.log_history
            if entry.get("loss") is not None
        ]
        losses = [
            entry.get("loss")
            for entry in trainer.state.log_history
            if entry.get("loss") is not None
        ]
        if steps and losses:
            plt.plot(steps, losses)
            plt.xlabel("step")
            plt.ylabel("loss")
            plt.title("Training loss")
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(Path(args.output_dir) / "training_loss.png")
    except Exception:
        pass


if __name__ == "__main__":
    main()
