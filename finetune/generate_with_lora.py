"""Generate text using a LoRA-adapted model and save output to a folder.

Saves generated newsletters to a new directory (default `distilled_model_output`).

Usage:
  python finetune/generate_with_lora.py --adapter_dir finetune/models/newsletter-lora-opt125m

"""
from __future__ import annotations

import argparse
from pathlib import Path
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


def load_model_and_tokenizer(adapter_dir: Path, base_model: str):
    # tokenizer may be saved in adapter_dir
    if (adapter_dir / "tokenizer.json").exists() or (adapter_dir / "vocab.json").exists():
        tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir), use_fast=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)

    # ensure pad token exists
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # load base model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype, low_cpu_mem_usage=True)

    # load LoRA adapter using PeftModel
    model = PeftModel.from_pretrained(base, str(adapter_dir), torch_dtype=dtype)
    model.to(device)
    model.eval()
    return model, tokenizer, device


def generate_newsletter(model, tokenizer, device, prompt: str, max_new_tokens: int = 512, temperature: float = 0.7, num_return_sequences: int = 1):
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature, top_p=0.95, num_return_sequences=num_return_sequences, pad_token_id=tokenizer.eos_token_id)

    texts = [tokenizer.decode(o, skip_special_tokens=True) for o in outputs]
    return texts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter_dir", default="finetune/models/newsletter-lora-opt125m", help="Path to LoRA adapter directory")
    parser.add_argument("--base_model", default="facebook/opt-125m", help="Base model name or path")
    parser.add_argument("--output_dir", default="distilled_model_output", help="Directory to write generated newsletters")
    parser.add_argument("--prompt", default=None, help="Optional prompt to guide generation")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--num_return_sequences", type=int, default=1)
    args = parser.parse_args()

    adapter_dir = Path(args.adapter_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.prompt:
        prompt = args.prompt
    else:
        # default newsletter prompt — asks for the two sections we used during training
        prompt = (
            "You are a concise newsletter writer. For the following articles, produce a newsletter with two sections:\n"
            "### Article Summary\n" 
            "Give a short 2-3 sentence summary of each key point.\n"
            "### Augmented Historical Context\n"
            "Provide brief historical background or relevant context for the items above.\n\n"
            "Write the newsletter now:\n"
        )

    print("Loading model and tokenizer...")
    model, tokenizer, device = load_model_and_tokenizer(adapter_dir, args.base_model)

    print("Generating newsletter...")
    texts = generate_newsletter(model, tokenizer, device, prompt, max_new_tokens=args.max_new_tokens, temperature=args.temperature, num_return_sequences=args.num_return_sequences)

    # save outputs
    for i, txt in enumerate(texts):
        ts = time.strftime("%Y%m%d_%H%M%S")
        filename = out_dir / f"newsletter_{ts}_{i}.md"
        with open(filename, "w", encoding="utf-8") as f:
            f.write(txt)
        print(f"Wrote: {filename}")


if __name__ == "__main__":
    main()
