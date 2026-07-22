"""Evaluate a generated newsletter with readability and context metrics.

The evaluator intentionally mirrors the original project workflow: it reads the
default newsletter, retrieves fresh Wikipedia context for each article title,
and compares each generated summary with that context using BERTScore. As a
result, evaluation requires network access and can vary as Wikipedia changes.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import textstat
from bert_score import score as bert_score

from pipeline import Article, WikipediaRetriever


# ---------- Helpers to parse newsletter markdown ----------

def load_newsletter(path: Path) -> str:
    """Read a newsletter and fail clearly when ``path`` is missing."""
    if not path.exists():
        raise FileNotFoundError(f"Newsletter file not found: {path}")
    return path.read_text(encoding="utf-8")


def parse_articles_from_newsletter(md: str) -> List[Dict[str, str]]:
    """Extract article titles and summary sections from newsletter Markdown.

    The parser assumes the format produced by ``NewsletterGenerator``: each
    article begins with ``##`` and its summary follows an ``### Article
    Summary`` heading.
    """
    lines = md.splitlines()
    articles: List[Dict[str, str]] = []
    current = None
    section = None

    for line in lines:
        # Start of a new article
        if line.startswith("## "):
            # Flush the previous article before starting a new one.
            if current is not None:
                current["summary_text"] = "\n".join(
                    current.get("summary_lines", [])
                ).strip()
                current.pop("summary_lines", None)
                articles.append(current)

            title = line[3:].strip()
            current = {"title": title, "summary_lines": []}
            section = None
            continue

        if current is None:
            continue

        # Section headers inside an article
        if line.startswith("### "):
            header = line.strip().lower()
            if "article summary" in header:
                section = "summary"
            else:
                section = None
            continue

        # Collect summary lines only while we're in the summary section
        if section == "summary":
            current["summary_lines"].append(line)

    # Flush last article
    if current is not None:
        current["summary_text"] = "\n".join(
            current.get("summary_lines", [])
        ).strip()
        current.pop("summary_lines", None)
        articles.append(current)

    return articles


# ---------- Build R(x_t) (Wikipedia context) for each article ----------


def build_rxt_for_articles(
    parsed_articles: List[Dict[str, str]],
    num_passages: int = 3,
) -> List[Tuple[str, str]]:
    """Build ``(summary, Wikipedia context)`` pairs for BERTScore.

    Each lightweight ``Article`` is constructed from the newsletter heading.
    Passing ``llm_client=None`` preserves the original title-based query and
    avoids an additional LLM call during evaluation.
    """
    retriever = WikipediaRetriever(num_passages=num_passages, llm_client=None)
    pairs: List[Tuple[str, str]] = []

    for index, article in enumerate(parsed_articles, start=1):
        raw_title = article["title"]
        summary_text = article["summary_text"]

        # Strip leading numbering such as "1. " or "2) " from the heading.
        clean_title = re.sub(r"^\d+[\.\)]\s*", "", raw_title).strip()
        if not clean_title:
            print(
                "[WARN] Empty title after cleaning for article heading: "
                f"{raw_title!r} – skipping."
            )
            continue

        # Only the title is used here; other fields satisfy the shared model.
        article_obj = Article(
            id=f"eval-{index}",
            title=clean_title,
            source="",
            url="",
            published=datetime.utcnow(),
            summary="",  # not needed for eval; retriever uses title/summary
        )

        wiki_passages = retriever.get_context(article_obj)
        if not wiki_passages:
            print(
                f"[WARN] No Wikipedia context for article: {raw_title!r} "
                f"(clean: {clean_title!r}) – skipping BERTScore for this item."
            )
            continue

        rxt_text = "\n\n".join(wiki_passages)
        pairs.append((summary_text, rxt_text))

    return pairs


# ---------- Metrics ----------

def compute_flesch(text: str) -> float:
    """Compute Flesch Reading Ease for the complete Markdown document."""
    # textstat returns a float; higher values indicate easier reading.
    return float(textstat.flesch_reading_ease(text))


def compute_bertscore_pairs(pairs: List[Tuple[str, str]]) -> Dict[str, float]:
    """Compute mean BERTScore for ``(summary, R(x_t))`` text pairs.

    Empty input returns NaNs so callers can still render a complete report.
    """
    if not pairs:
        return {
            "precision": float("nan"),
            "recall": float("nan"),
            "f1": float("nan"),
        }

    candidates = [pair[0] for pair in pairs]
    references = [pair[1] for pair in pairs]

    precision, recall, f1 = bert_score(
        cands=candidates,
        refs=references,
        lang="en",
        rescale_with_baseline=True,
    )

    return {
        "precision": float(precision.mean().item()),
        "recall": float(recall.mean().item()),
        "f1": float(f1.mean().item()),
    }


# ---------- Main evaluation ----------

def evaluate_newsletter(newsletter_path: Path, label: str) -> Dict[str, object]:
    """Evaluate one newsletter and return its aggregate metrics."""
    print(f"\n=== Evaluating {label} newsletter: {newsletter_path} ===")
    md = load_newsletter(newsletter_path)

    flesch = compute_flesch(md)
    print(f"Flesch Reading Ease ({label}): {flesch:.2f}")

    parsed_articles = parse_articles_from_newsletter(md)
    print(f"Parsed {len(parsed_articles)} articles from {label} newsletter.")

    # Context alignment (summary vs R(x_t))
    pairs_context = build_rxt_for_articles(parsed_articles)
    print(
        f"Built {len(pairs_context)} (summary, R(x_t)) pairs for "
        f"BERTScore-context ({label})."
    )
    bert_context = compute_bertscore_pairs(pairs_context)

    print(
        f"BERTScore vs R(x_t) ({label}) – "
        f"P: {bert_context['precision']:.4f}, "
        f"R: {bert_context['recall']:.4f}, F1: {bert_context['f1']:.4f}"
    )

    return {
        "flesch": flesch,
        "bert": bert_context,
        "num_articles": len(parsed_articles),
        "num_pairs": len(pairs_context),
    }


def main() -> None:
    """Evaluate the project's default OpenAI newsletter output."""
    # Preserve the original fixed path and label used by this exploratory script.
    # Adjust this path if you change output_dir in config.yaml.
    openai_path = Path("output") / "newsletter.md"

    results = evaluate_newsletter(openai_path, label="OpenAI")

    print("\n=== Summary ===")
    print(f"  Articles parsed: {results['num_articles']}")
    print(f"  BERTScore pairs: {results['num_pairs']}")
    print(f"  Flesch Reading Ease: {results['flesch']:.2f}")
    bert_metrics = results["bert"]
    print(
        f"  BERTScore – P: {bert_metrics['precision']:.4f}, "
        f"R: {bert_metrics['recall']:.4f}, "
        f"F1: {bert_metrics['f1']:.4f}"
    )


if __name__ == "__main__":
    main()
