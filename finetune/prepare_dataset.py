"""Prepare training data for finetuning a small LLM.

This script parses generated newsletter `.md` files (one or more) that the
project writes under `output/` and converts them to a JSONL dataset of
input/output pairs suitable for supervised fine-tuning (SFT).

Each example produced has the structure:
  { "input": "<prompt text>", "output": "<desired model response>" }

The script reconstructs a simplified prompt from the title, an optional RSS
body, and a generic background instruction. The output is the exact
LLM-produced Markdown sections (Article Summary + Augmented Historical
Context).

Usage:
  python3 -m finetune.prepare_dataset \
      --inputs output/newsletter.md \
      --out finetune/dataset/newsletter.jsonl

You can supply multiple input markdown files.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import List


def parse_newsletter_md(path: Path) -> List[dict]:
    """Parse a newsletter Markdown file into SFT training examples.

    Expect each item in the newsletter to start with a level-2 header like:
      ## 1. Title of the article

    After that the script expects a couple of metadata lines, then the LLM's
    output block (which contains the two required sections). We treat the
    model output block as the target 'output' and construct an 'input' prompt
    using the title and the RSS body lines found earlier in the block.
    """
    text = path.read_text(encoding="utf-8")

    # Split only on the numbered article headings emitted by the generator.
    parts = re.split(r"\n## \d+\. ", text)
    examples = []
    # The first part is the document header.
    for part in parts[1:]:
        # The first line of each part is the article title.
        lines = part.strip().splitlines()
        if not lines:
            continue
        title = lines[0].strip()

        # Look for the LLM output block by finding the first line that
        # starts with '### Article Summary' — everything from there until
        # the '---' separator (or end of part) is considered the model output.
        joined = "\n".join(lines[1:])
        output_match = re.search(
            r"(### Article Summary[\s\S]*?)(?:\n---|$)", joined
        )
        if not output_match:
            # Preserve the original fallback for older newsletter formats.
            model_out = joined.strip()
        else:
            model_out = output_match.group(1).strip()

        # Older outputs may contain an RSS body; current outputs leave this blank.
        body_match = re.search(r"Body \(from RSS\):\n([\s\S]*?)(?:\n\n|$)", part)
        body_excerpt = body_match.group(1).strip() if body_match else ""

        # Reconstruct the simplified prompt expected by the training scripts.
        prompt = (
            f"Title: {title}\n"
            f"Body: {body_excerpt}\n"
            "Background: Use the Wikipedia context you have available.\n"
            "Task: Produce a short Article Summary and Augmented Historical Context."
        )

        examples.append({"input": prompt, "output": model_out})

    return examples


def main() -> None:
    """Convert one or more generated newsletters into a JSONL dataset."""
    parser = argparse.ArgumentParser(
        description="Prepare newsletter Markdown for supervised fine-tuning."
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Input newsletter Markdown files",
    )
    parser.add_argument("--out", required=True, help="Output JSONL path")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_examples = []
    for input_path in args.inputs:
        examples = parse_newsletter_md(Path(input_path))
        all_examples.extend(examples)

    with open(out_path, "w", encoding="utf-8") as output_file:
        for example in all_examples:
            output_file.write(json.dumps(example, ensure_ascii=False) + "\n")

    print(f"Wrote {len(all_examples)} examples to {out_path}")


if __name__ == "__main__":
    main()
