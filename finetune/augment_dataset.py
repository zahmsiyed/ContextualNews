"""Augment a JSONL SFT dataset using the project's LLM client.

This script reads a JSONL file of {input, output} examples, and for each
example asks the LLM to produce N paraphrases of the output (maintaining the
two-section Markdown format). Augmented examples are written to a new JSONL
file (original examples are always included).

Usage:
  python finetune/augment_dataset.py --in finetune/dataset/newsletter.jsonl --out finetune/dataset/newsletter.aug.jsonl --n 3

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
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_jsonl(path: Path) -> List[dict]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def save_jsonl(path: Path, examples: List[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")


def make_paraphrase_prompt(original_input: str, original_output: str) -> str:
    return (
        "You are a careful editor. Given an article prompt and its ideal newsletter "
        "item (with two sections: '### Article Summary' and '### Augmented Historical Context'), "
        "produce a paraphrased version of the newsletter item that preserves meaning and facts, "
        "keeps the same two-section Markdown structure, and is roughly the same length. "
        "Return only the paraphrased newsletter item, nothing else.\n\n"
        f"PROMPT:\n{original_input}\n\nORIGINAL_ITEM:\n{original_output}\n\nPARAPHRASED_ITEM:\n"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="in_path", required=True)
    p.add_argument("--out", dest="out_path", required=True)
    p.add_argument("--n", type=int, default=2, help="Paraphrases per example")
    args = p.parse_args()

    in_path = Path(args.in_path)
    out_path = Path(args.out_path)

    cfg = load_config()
    provider = cfg["llm"].get("provider", "openai").lower()
    if provider == "openai":
        model_name = cfg["llm"].get("openai_model") or cfg["llm"].get("model")
        if not model_name:
            raise KeyError("No OpenAI model configured. Set llm.openai_model in config.yaml.")
        model_path = None
    elif provider == "llama":
        model_name = cfg["llm"].get("llama_model_path") or cfg["llm"].get("model")
        model_path = cfg["llm"].get("llama_model_path")
        if not model_name:
            raise KeyError("No llama.cpp model configured. Set llm.llama_model_path in config.yaml.")
    else:
        raise ValueError(f"Unsupported provider: {provider}. Use 'openai' or 'llama'.")

    llm_cfg = LLMConfig(
        provider=provider,
        model=model_name,
        model_path=model_path,
        temperature=cfg["llm"].get("temperature", 0.3),
        max_tokens=cfg["llm"].get("max_tokens", 600),
    )
    llm = LLMClient(llm_cfg)

    examples = load_jsonl(in_path)

    augmented = []
    for ex in examples:
        augmented.append(ex)  # keep original
        paraphrases = []
        for i in range(args.n):
            prompt = make_paraphrase_prompt(ex.get("input"), ex.get("output"))
            try:
                paraphr = llm.generate(prompt)
            except Exception as e:
                print(f"LLM call failed: {e}")
                paraphr = ex.get("output")
            paraphrases.append(paraphr)

        for p_text in paraphrases:
            augmented.append({"input": ex.get("input"), "output": p_text})

    save_jsonl(out_path, augmented)
    print(f"Wrote {len(augmented)} examples to {out_path}")


if __name__ == "__main__":
    main()
