"""Prepare training data for finetuning a small LLM.

This script parses generated newsletter `.md` files (one or more) that the
project writes under `output/` and converts them to a JSONL dataset of
input/output pairs suitable for supervised fine-tuning (SFT).

Each example produced has the structure:
  { "input": "<prompt text>", "output": "<desired model response>" }

The prompt template used here mirrors the production prompt given to the
assistant when generating newsletter items (title, source, published, body,
and background snippets). The output is the exact LLM-produced Markdown
sections (Article Summary + Augmented Historical Context).

Usage:
  python finetune/prepare_dataset.py --inputs output/newsletter.md --out dataset/newsletter.jsonl

You can supply multiple input markdown files.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
import json
from typing import List


def parse_newsletter_md(path: Path) -> List[dict]:
    """Parse a newsletter markdown file into training examples.

    Expect each item in the newsletter to start with a level-2 header like:
      ## 1. Title of the article

    After that the script expects a couple of metadata lines, then the LLM's
    output block (which contains the two required sections). We treat the
    model output block as the target 'output' and construct an 'input' prompt
    using the title and the RSS body lines found earlier in the block.
    """
    text = path.read_text(encoding="utf-8")

    # Split into items using '## ' headings
    parts = re.split(r"\n## \d+\. ", text)
    examples = []
    # first part is the doc header
    for part in parts[1:]:
        # the first line of part is the title
        lines = part.strip().splitlines()
        if not lines:
            continue
        title = lines[0].strip()

        # Look for the LLM output block by finding the first line that
        # starts with '### Article Summary' — everything from there until
        # the '---' separator (or end of part) is considered the model output.
        joined = "\n".join(lines[1:])
        m = re.search(r"(### Article Summary[\s\S]*?)(?:\n---|$)", joined)
        if not m:
            # fallback: use everything after metadata lines
            model_out = joined.strip()
        else:
            model_out = m.group(1).strip()

        # Extract a short body excerpt from the 'Body (from RSS):' line if present
        body_match = re.search(r"Body \(from RSS\):\n([\s\S]*?)(?:\n\n|$)", part)
        body_excerpt = body_match.group(1).strip() if body_match else ""

        # Build the input prompt similar to what production uses
        prompt = (
            f"Title: {title}\n"
            f"Body: {body_excerpt}\n"
            "Background: Use the Wikipedia context you have available.\n"
            "Task: Produce a short Article Summary and Augmented Historical Context."
        )

        examples.append({"input": prompt, "output": model_out})

    return examples


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", nargs="+", required=True, help="Input newsletter markdown files")
    p.add_argument("--out", required=True, help="Output JSONL path")
    args = p.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_examples = []
    for ip in args.inputs:
        examples = parse_newsletter_md(Path(ip))
        all_examples.extend(examples)

    with open(out_path, "w", encoding="utf-8") as f:
        for ex in all_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"Wrote {len(all_examples)} examples to {out_path}")


if __name__ == "__main__":
    main()
