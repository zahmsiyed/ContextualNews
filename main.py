from __future__ import annotations
from datetime import date

import yaml
from pathlib import Path

from llm_client import LLMClient, LLMConfig
from pipeline import (
    NewsFetcher,
    InterestMatcher,
    Ranker,
    WikipediaRetriever,
    NewsletterGenerator,
)
import os
from dotenv import load_dotenv
from openai import RateLimitError

def load_config(path = "config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def build_llm_config(section: dict, default_provider: str = "openai") -> LLMConfig:
    provider = section.get("provider", default_provider).lower()
    model_name = (
        section.get("openai_model")
        or section.get("model")
        or section.get("llama_model_path")
        or ""
    )
    return LLMConfig(
        provider=provider,
        model=model_name,
        model_path=section.get("llama_model_path"),
        temperature=section.get("temperature", 0.3),
        max_tokens=section.get("max_tokens", 600),
    )


def main():
    cfg = load_config()

    load_dotenv()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    newsletter_cfg = build_llm_config(cfg.get("llm", {}))
    wiki_cfg = build_llm_config(cfg.get("llm_wiki", cfg.get("llm", {})))

    if newsletter_cfg.provider == "openai" and "OPENAI_API_KEY" not in os.environ:
        raise RuntimeError("OPENAI_API_KEY not set. Add it to your environment or .env file.")

    out_dir = Path(cfg["llm"].get("output_dir", "output"))

    newsletter_client = LLMClient(newsletter_cfg)
    wiki_client = LLMClient(wiki_cfg)

    # 1. Fetch news
    fetcher = NewsFetcher(
        feed_urls=cfg["rss_sources"],
        # Hard cap total fetched articles; default to 5 if not set.
        max_total=cfg["retrieval"].get("num_articles", 5),
    )
    articles = fetcher.fetch()

    if not articles:
        print("No articles fetched; check RSS URLs.")
        return

    # 2. Interest matching
    matcher = InterestMatcher(cfg["interest"]["description"])
    scored = matcher.score(articles)

    # 3. Ranking
    ranker = Ranker()
    ranked = ranker.rank(scored)

    top_n = cfg["retrieval"].get("num_top_articles", 5)
    top_articles = [a for (a, _) in ranked[:top_n]]

    # 4. Wikipedia retrieval
    retriever = WikipediaRetriever(
        num_passages=cfg["retrieval"].get("num_wiki_passages", 3),
        llm_client=wiki_client,
    )
    wiki_contexts = {a.id: retriever.get_context(a) for a in top_articles}

    # 5. Newsletter generation
    generator = NewsletterGenerator(newsletter_client)
    if newsletter_cfg.provider == "openai":
        try:
            newsletter_md = generator.generate_newsletter(top_articles, wiki_contexts)
        except RateLimitError as e:
            print(f"OpenAI rate limit hit: {e}. Try again later or reduce article count.")
            return
    else:
        newsletter_md = generator.generate_newsletter(top_articles, wiki_contexts)

    # Ensure the chosen output directory exists and write the newsletter
    out_dir.mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()
    out_path = out_dir / f"newsletter_{today}.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(newsletter_md)
    print(f"Newsletter written to {out_path}")


if __name__ == "__main__":
    main()
