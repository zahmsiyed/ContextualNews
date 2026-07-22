"""Generate text using a LoRA-adapted model and save output to a folder.

Saved sequences include both the supplied prompt and sampled continuation. The
default output directory is ``distilled_model_output``.

Usage:
  python -m finetune.generate_with_lora --adapter_dir finetune/models/newsletter-lora-opt125m

"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase


DEFAULT_PROMPT = (
    "You are a concise newsletter writer. For the following articles, produce a "
    "newsletter with two sections:\n"
    "### Article Summary\n"
    "Give a short 2-3 sentence summary of each key point.\n"
    "### Augmented Historical Context\n"
    "Provide brief historical background or relevant context for the items above.\n\n"
    "Write the newsletter now:\n"
)


def load_model_and_tokenizer(
    adapter_dir: Path, base_model: str
) -> tuple[PeftModel, PreTrainedTokenizerBase, str]:
    """Load a base model, its LoRA adapter, and a compatible tokenizer."""
    # Prefer the tokenizer saved alongside the adapter when it is available.
    if (adapter_dir / "tokenizer.json").exists() or (
        adapter_dir / "vocab.json"
    ).exists():
        tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir), use_fast=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)

    # Generation requires a pad id even for single-sequence causal decoding.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Preserve the original CUDA/CPU device and precision selection.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )

    # PeftModel composes the small trained adapter with the frozen base model.
    model = PeftModel.from_pretrained(base, str(adapter_dir), torch_dtype=dtype)
    model.to(device)
    model.eval()
    return model, tokenizer, device


def generate_newsletter(
    model: PeftModel,
    tokenizer: PreTrainedTokenizerBase,
    device: str,
    prompt: str,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    num_return_sequences: int = 1,
) -> list[str]:
    """Sample one or more complete prompt-plus-continuation sequences."""
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            num_return_sequences=num_return_sequences,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Decode the full sequence intentionally; existing output includes the prompt.
    texts = [tokenizer.decode(o, skip_special_tokens=True) for o in outputs]
    return texts


def main() -> None:
    """Generate newsletter text and save sampled sequences as Markdown."""
    parser = argparse.ArgumentParser(
        description="Generate text with a saved newsletter LoRA adapter."
    )
    parser.add_argument(
        "--adapter_dir",
        default="finetune/models/newsletter-lora-opt125m",
        help="Path to LoRA adapter directory",
    )
    parser.add_argument(
        "--base_model",
        default="facebook/opt-125m",
        help="Base model name or path",
    )
    parser.add_argument(
        "--output_dir",
        default="distilled_model_output",
        help="Directory to write generated newsletters",
    )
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
        prompt = DEFAULT_PROMPT

    print("Loading model and tokenizer...")
    model, tokenizer, device = load_model_and_tokenizer(adapter_dir, args.base_model)

    print("Generating newsletter...")
    texts = generate_newsletter(
        model,
        tokenizer,
        device,
        prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        num_return_sequences=args.num_return_sequences,
    )

    # Keep the original timestamp-plus-index naming convention.
    for index, text in enumerate(texts):
        ts = time.strftime("%Y%m%d_%H%M%S")
        filename = out_dir / f"newsletter_{ts}_{index}.md"
        with open(filename, "w", encoding="utf-8") as output_file:
            output_file.write(text)
        print(f"Wrote: {filename}")


if __name__ == "__main__":
    main()
