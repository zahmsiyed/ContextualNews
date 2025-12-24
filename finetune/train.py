"""Training pipeline for fine-tuning a small LLM using LoRA (PEFT).

This is a lightweight script that loads a JSONL dataset prepared by
`prepare_dataset.py` (records with `input` and `output` fields), tokenizes
them using a specified Hugging Face model/tokenizer, and fine-tunes the model
with PEFT (LoRA) using the Transformers `Trainer` API.

This script is intended as a starting point. Training large models requires
GPU(s), appropriate bitsandbytes support, and careful hyperparameter tuning.

Usage (example):
  pip install -r requirements.txt
  python finetune/train.py \
      --data dataset/newsletter.jsonl \
      --output_dir models/newsletter-lora \
      --model_name_or_path facebook/opt-1.3b \
      --per_device_train_batch_size 8 \
      --num_train_epochs 3

Notes:
 - If you want to use 8-bit/4-bit training via bitsandbytes, set `--use_bnb`.
 - This script uses PEFT's `get_peft_model` to attach LoRA adapters.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from peft import LoraConfig, get_peft_model, TaskType
from dataclasses import dataclass

@dataclass
class DataCollatorForCausalLM:
    tokenizer: AutoTokenizer

    def __call__(self, features):
        # features: list of dicts with 'input_ids' and 'labels' (both lists of ints)
        input_ids = [f["input_ids"] for f in features]
        labels = [f["labels"] for f in features]

        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id

        # determine max length for this batch
        max_len = max(len(x) for x in input_ids)

        padded_input_ids = []
        attention_masks = []
        padded_labels = []
        for ids, labs in zip(input_ids, labels):
            seq_len = len(ids)
            pad_len = max_len - seq_len
            padded_input_ids.append(ids + [pad_token_id] * pad_len)
            attention_masks.append([1] * seq_len + [0] * pad_len)

            # labels: may be shorter than input_ids (if prompt-only or truncated targets)
            lab_pad_len = max_len - len(labs)
            padded_lab = labs + [pad_token_id] * lab_pad_len
            padded_labels.append(padded_lab)

        # convert to tensors
        input_ids_tensor = torch.tensor(padded_input_ids, dtype=torch.long)
        attention_mask_tensor = torch.tensor(attention_masks, dtype=torch.long)
        labels_tensor = torch.tensor(padded_labels, dtype=torch.long)

        # mask padding tokens in labels with -100
        labels_tensor[labels_tensor == pad_token_id] = -100

        return {"input_ids": input_ids_tensor, "attention_mask": attention_mask_tensor, "labels": labels_tensor}


def load_jsonl(path: str):
    return load_dataset("json", data_files={"train": path}, split="train")


def make_prompt(example: dict) -> str:
    # The examples have 'input' and 'output' fields
    return example["input"]


def preprocess(examples, tokenizer, max_length=1024):
    # Build single sequence per example: prompt (input) followed by target (output).
    # Labels are the same as the full token ids but with prompt positions set to -100
    inputs = examples["input"]
    targets = examples["output"]

    batch_input_ids = []
    batch_labels = []
    for prompt, target in zip(inputs, targets):
        # tokenize prompt and target separately so we can mask prompt tokens in labels
        prompt_ids = tokenizer(prompt, truncation=True, padding=False, max_length=max_length).get("input_ids", [])
        # allow target to occupy the remaining space
        remaining = max_length - len(prompt_ids)
        if remaining <= 0:
            # prompt too long; truncate prompt to fit (labels will be all -100)
            prompt_ids = prompt_ids[: max_length]
            target_ids = []
        else:
            target_ids = tokenizer(target, truncation=True, padding=False, max_length=remaining).get("input_ids", [])

        input_ids = prompt_ids + target_ids

        # labels: mask prompt part with -100 so loss is computed only on target tokens
        labels = [-100] * len(prompt_ids) + target_ids.copy()

        batch_input_ids.append(input_ids)
        batch_labels.append(labels)

    return {"input_ids": batch_input_ids, "labels": batch_labels}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to JSONL dataset")
    parser.add_argument("--output_dir")
    parser.add_argument("--model_name_or_path", default="facebook/opt-1.3b")
    parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--use_bnb", action="store_true", help="Use bitsandbytes 8-bit/4-bit if available")
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=float, default=16)
    parser.add_argument("--dry_run", action="store_true", help="Tokenize and collate a few examples, then exit")
    args = parser.parse_args()

    # Allow running with --dry_run without specifying --output_dir
    if not args.dry_run and not args.output_dir:
        parser.error("--output_dir is required unless --dry_run is set")

    ds = load_jsonl(args.data)
    print(f"Loaded {len(ds)} examples")

    # split train/eval
    ds = ds.train_test_split(test_size=0.1, seed=42)
    train_ds = ds['train']
    eval_ds = ds['test']

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token

    # Prepare model
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        low_cpu_mem_usage=True,
    )

    # Setup LoRA
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
    )
    model = get_peft_model(model, peft_config)

    # Tokenize dataset (batched)
    # Tokenize datasets (batched)
    tokenized_train = train_ds.map(lambda x: preprocess(x, tokenizer), batched=True, remove_columns=train_ds.column_names)
    tokenized_eval = eval_ds.map(lambda x: preprocess(x, tokenizer), batched=True, remove_columns=eval_ds.column_names)

    data_collator = DataCollatorForCausalLM(tokenizer)

    if args.dry_run:
        # run a small tokenization+collation check to surface shapes and labels
        n = 3
        n = min(n, len(train_ds))
        sample = train_ds.select(range(n))
        batch = {"input": sample["input"], "output": sample["output"]}
        pre = preprocess(batch, tokenizer)
        features = [{"input_ids": ii, "labels": lab} for ii, lab in zip(pre["input_ids"], pre["labels"]) ]
        collated = data_collator(features)
        print("Dry-run collated batch shapes:")
        print("  input_ids:", getattr(collated.get("input_ids"), "shape", None))
        print("  attention_mask:", getattr(collated.get("attention_mask"), "shape", None))
        print("  labels:", getattr(collated.get("labels"), "shape", None))
        # show a small sample of the labels to verify -100 masking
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
        # Do not report to tensorboard by default; user requested a simple loss plot instead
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

    # evaluate and save metrics
    eval_metrics = trainer.evaluate()
    # compute simple perplexity if eval_loss available
    import math
    perplexity = math.exp(eval_metrics["eval_loss"]) if "eval_loss" in eval_metrics else None
    results = {"eval_metrics": eval_metrics, "perplexity": perplexity}
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(args.output_dir) / "eval_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # save model and tokenizer
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    # export a simple training loss plot from trainer.state.log_history
    try:
        import matplotlib.pyplot as plt
        steps = [s.get("step") for s in trainer.state.log_history if s.get("loss") is not None]
        losses = [s.get("loss") for s in trainer.state.log_history if s.get("loss") is not None]
        if steps and losses:
            plt.plot(steps, losses)
            plt.xlabel('step')
            plt.ylabel('loss')
            plt.title('Training loss')
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(Path(args.output_dir) / "training_loss.png")
    except Exception:
        pass


if __name__ == "__main__":
    main()
