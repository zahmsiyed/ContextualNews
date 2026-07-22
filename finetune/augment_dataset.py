"""Augment a JSONL SFT dataset using the project's LLM client.

This script reads a JSONL file of {input, output} examples, and for each
example asks the LLM to produce N paraphrases of the output (maintaining the
two-section Markdown format). Augmented examples are written to a new JSONL
file (original examples are always included).

Usage:
  python3 -m finetune.augment_dataset \
      --in finetune/dataset/newsletter.jsonl \
      --out finetune/dataset/newsletter.aug.jsonl \
      --n 3

Note: This will call the LLM and incur API usage. The script uses the same
LLM configuration as `main.py` via `config.yaml`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import yaml

from llm_client import LLMClient, LLMConfig


def load_config(path: str = "config.yaml") -> dict:
    """Load the project's YAML configuration from ``path``."""
    with open(path, "r", encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def load_jsonl(path: Path) -> List[dict]:
    """Load non-empty JSONL records from ``path``."""
    examples = []
    with open(path, "r", encoding="utf-8") as data_file:
        for line in data_file:
            if line.strip():
                examples.append(json.loads(line))
    return examples


def save_jsonl(path: Path, examples: List[dict]) -> None:
    """Write examples as UTF-8 JSONL, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as data_file:
        for example in examples:
            data_file.write(json.dumps(example, ensure_ascii=False) + "\n")


def make_paraphrase_prompt(original_input: str, original_output: str) -> str:
    """Build the editing prompt used for each augmented response."""
    return (
        "You are a careful editor. Given an article prompt and its ideal newsletter "
        "item (with two sections: '### Article Summary' and '### Augmented "
        "Historical Context'), produce a paraphrased version of the newsletter "
        "item that preserves meaning and facts, "
        "keeps the same two-section Markdown structure, and is roughly the same length. "
        "Return only the paraphrased newsletter item, nothing else.\n\n"
        f"PROMPT:\n{original_input}\n\nORIGINAL_ITEM:\n{original_output}\n\n"
        "PARAPHRASED_ITEM:\n"
    )


def main() -> None:
    """Create original-plus-paraphrase examples using the configured LLM."""
    parser = argparse.ArgumentParser(
        description="Augment a newsletter JSONL dataset with LLM paraphrases."
    )
    parser.add_argument("--in", dest="in_path", required=True)
    parser.add_argument("--out", dest="out_path", required=True)
    parser.add_argument("--n", type=int, default=2, help="Paraphrases per example")
    args = parser.parse_args()

    in_path = Path(args.in_path)
    out_path = Path(args.out_path)

    config = load_config()
    provider = config["llm"].get("provider", "openai").lower()
    if provider == "openai":
        model_name = config["llm"].get("openai_model") or config["llm"].get("model")
        if not model_name:
            raise KeyError("No OpenAI model configured. Set llm.openai_model in config.yaml.")
        model_path = None
    elif provider == "llama":
        model_name = config["llm"].get("llama_model_path") or config["llm"].get(
            "model"
        )
        model_path = config["llm"].get("llama_model_path")
        if not model_name:
            raise KeyError(
                "No llama.cpp model configured. "
                "Set llm.llama_model_path in config.yaml."
            )
    else:
        raise ValueError(f"Unsupported provider: {provider}. Use 'openai' or 'llama'.")

    llm_config = LLMConfig(
        provider=provider,
        model=model_name,
        model_path=model_path,
        temperature=config["llm"].get("temperature", 0.3),
        max_tokens=config["llm"].get("max_tokens", 600),
    )
    llm = LLMClient(llm_config)

    examples = load_jsonl(in_path)

    augmented = []
    for example in examples:
        # Always retain the source example before its generated variants.
        augmented.append(example)
        paraphrases = []
        for _ in range(args.n):
            prompt = make_paraphrase_prompt(
                example.get("input"), example.get("output")
            )
            try:
                paraphrase = llm.generate(prompt)
            except Exception as exc:
                print(f"LLM call failed: {exc}")
                # Preserve cardinality by falling back to the original output.
                paraphrase = example.get("output")
            paraphrases.append(paraphrase)

        for paraphrase in paraphrases:
            augmented.append(
                {"input": example.get("input"), "output": paraphrase}
            )

    save_jsonl(out_path, augmented)
    print(f"Wrote {len(augmented)} examples to {out_path}")


if __name__ == "__main__":
    main()
