from __future__ import annotations
from pathlib import Path
from typing import List, Dict, Tuple

from datetime import datetime

from bert_score import score as bert_score
import textstat

from pipeline import Article, WikipediaRetriever
import re


# ---------- Helpers to parse newsletter markdown ----------

def load_newsletter(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Newsletter file not found: {path}")
    return path.read_text(encoding="utf-8")


def parse_articles_from_newsletter(md: str) -> List[Dict[str, str]]:
    """
    Parse the newsletter markdown and extract per-article:
      - title
      - summary_text (text under '### Article Summary')
    Assumes the format produced by NewsletterGenerator.
    """
    lines = md.splitlines()
    articles: List[Dict[str, str]] = []
    current = None
    section = None

    for line in lines:
        # Start of a new article
        if line.startswith("## "):
            # flush previous
            if current is not None:
                current["summary_text"] = "\n".join(current.get("summary_lines", [])).strip()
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
        current["summary_text"] = "\n".join(current.get("summary_lines", [])).strip()
        current.pop("summary_lines", None)
        articles.append(current)

    return articles


# ---------- Build R(x_t) (Wikipedia context) for each article ----------


def build_rxt_for_articles(
    parsed_articles: List[Dict[str, str]],
    num_passages: int = 3,
) -> List[Tuple[str, str]]:
    """
    For each parsed newsletter article, construct a lightweight Article instance
    directly from the newsletter heading and call WikipediaRetriever (with
    llm_client=None) to get R(x_t) as concatenated Wikipedia summaries.

    This avoids relying on previously stored RSS metadata and remains robust
    even if titles have shifted.
    """
    retriever = WikipediaRetriever(num_passages=num_passages, llm_client=None)
    pairs: List[Tuple[str, str]] = []

    for idx, art in enumerate(parsed_articles, start=1):
        raw_title = art["title"]
        summary_text = art["summary_text"]

        # Strip any leading numbering like "1. " or "2) " from the newsletter heading
        clean_title = re.sub(r"^\d+[\.\)]\s*", "", raw_title).strip()
        if not clean_title:
            print(f"[WARN] Empty title after cleaning for article heading: {raw_title!r} – skipping.")
            continue

        article_obj = Article(
            id=f"eval-{idx}",
            title=clean_title,
            source="",
            url="",
            published=datetime.utcnow(),
            summary="",  # not needed for eval; retriever uses title/summary
        )

        wiki_passages = retriever.get_context(article_obj)
        if not wiki_passages:
            print(f"[WARN] No Wikipedia context for article: {raw_title!r} (clean: {clean_title!r}) – skipping BERTScore for this item.")
            continue

        rxt_text = "\n\n".join(wiki_passages)
        pairs.append((summary_text, rxt_text))

    return pairs


# ---------- Build (summary, article_body) pairs for BERTScore-article ----------

# ---------- Metrics ----------

def compute_flesch(text: str) -> float:
    """Compute Flesch Reading Ease using textstat."""
    # textstat returns a float; higher is easier to read.
    return float(textstat.flesch_reading_ease(text))


def compute_bertscore_pairs(pairs: List[Tuple[str, str]]) -> Dict[str, float]:
    """
    Given list of (summary_text, rxt_text) pairs, compute BERTScore
    between each summary and its R(x_t) context.

    Returns dict with average precision, recall, and f1.
    """
    if not pairs:
        return {"precision": float("nan"), "recall": float("nan"), "f1": float("nan")}

    cands = [p[0] for p in pairs]
    refs = [p[1] for p in pairs]

    P, R, F1 = bert_score(
        cands=cands,
        refs=refs,
        lang="en",
        rescale_with_baseline=True,
    )

    return {
        "precision": float(P.mean().item()),
        "recall": float(R.mean().item()),
        "f1": float(F1.mean().item()),
    }


# ---------- Main evaluation ----------

def evaluate_newsletter(newsletter_path: Path, label: str) -> Dict[str, object]:
    print(f"\n=== Evaluating {label} newsletter: {newsletter_path} ===")
    md = load_newsletter(newsletter_path)

    flesch = compute_flesch(md)
    print(f"Flesch Reading Ease ({label}): {flesch:.2f}")

    parsed_articles = parse_articles_from_newsletter(md)
    print(f"Parsed {len(parsed_articles)} articles from {label} newsletter.")

    # Context alignment (summary vs R(x_t))
    pairs_context = build_rxt_for_articles(parsed_articles)
    print(f"Built {len(pairs_context)} (summary, R(x_t)) pairs for BERTScore-context ({label}).")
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


def main():
    # Adjust this path if you change output_dir in config.yaml
    openai_path = Path("output") / "newsletter.md"

    res = evaluate_newsletter(openai_path, label="OpenAI")

    print("\n=== Summary ===")
    print(f"  Articles parsed: {res['num_articles']}")
    print(f"  BERTScore pairs: {res['num_pairs']}")
    print(f"  Flesch Reading Ease: {res['flesch']:.2f}")
    bert = res["bert"]
    print(
        f"  BERTScore – P: {bert['precision']:.4f}, "
        f"R: {bert['recall']:.4f}, F1: {bert['f1']:.4f}"
    )


if __name__ == "__main__":
    main()
