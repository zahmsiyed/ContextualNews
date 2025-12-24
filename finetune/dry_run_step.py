"""Perform a single-step LoRA finetuning update on one example (dry run).

This script is meant to validate the fine-tuning pipeline quickly without
running a full Trainer loop. It:
 - loads the first example from a JSONL dataset
 - prepares concatenated prompt+target tokens for a causal LM
 - masks prompt tokens in labels (set to -100)
 - attaches a LoRA adapter and runs one optimizer step
 - saves the LoRA weights to the given output directory
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model


def load_first_example(path: Path):
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                return json.loads(line)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--model', default='facebook/opt-125m')
    parser.add_argument('--output_dir', required=True)
    args = parser.parse_args()

    example = load_first_example(Path(args.data))
    if example is None:
        raise SystemExit('No examples found')

    prompt = example['input']
    target = example['output']

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32)

    peft_config = LoraConfig(
        task_type='CAUSAL_LM',
        inference_mode=False,
        r=4,
        lora_alpha=8,
        lora_dropout=0.05,
    )
    model = get_peft_model(model, peft_config)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    # Tokenize prompt and target separately to compute prompt length
    tok_prompt = tokenizer(prompt, return_tensors='pt')
    tok_target = tokenizer(target, return_tensors='pt')

    input_ids = torch.cat([tok_prompt['input_ids'], tok_target['input_ids']], dim=1).to(device)
    attention_mask = torch.cat([tok_prompt['attention_mask'], tok_target['attention_mask']], dim=1).to(device)

    labels = input_ids.clone()
    # mask prompt tokens
    labels[:, : tok_prompt['input_ids'].size(1)] = -100

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    loss = outputs.loss
    loss.backward()
    optimizer.step()

    print(f"One-step training loss: {loss.item():.4f}")

    # Save adapters / peft weights
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print(f"Saved LoRA-adapted model to {args.output_dir}")


if __name__ == '__main__':
    main()
