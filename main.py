"""Command-line entry point for generating a contextual news newsletter."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from openai import RateLimitError

from config_helpers import build_llm_config, load_config
from llm_client import LLMClient
from pipeline import (
    InterestMatcher,
    NewsletterGenerator,
    NewsFetcher,
    Ranker,
    WikipediaRetriever,
)


def main() -> None:
    """Run the configured newsletter pipeline and write its Markdown output."""

    config = load_config()

    load_dotenv()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    newsletter_config = build_llm_config(config.get("llm", {}))
    wiki_config = build_llm_config(
        config.get("llm_wiki", config.get("llm", {}))
    )

    if (
        newsletter_config.provider == "openai"
        and "OPENAI_API_KEY" not in os.environ
    ):
        raise RuntimeError(
            "OPENAI_API_KEY not set. Add it to your environment or .env file."
        )

    output_dir = Path(config["llm"].get("output_dir", "output"))

    newsletter_client = LLMClient(newsletter_config)
    wiki_client = LLMClient(wiki_config)

    # Fetching is globally capped in feed order by NewsFetcher.
    fetcher = NewsFetcher(
        feed_urls=config["rss_sources"],
        max_total=config["retrieval"].get("num_articles", 5),
    )
    articles = fetcher.fetch()

    if not articles:
        print("No articles fetched; check RSS URLs.")
        return

    matcher = InterestMatcher(config["interest"]["description"])
    scored_articles = matcher.score(articles)

    ranker = Ranker()
    ranked_articles = ranker.rank(scored_articles)

    top_n = config["retrieval"].get("num_top_articles", 5)
    top_articles = [article for article, _score in ranked_articles[:top_n]]

    retriever = WikipediaRetriever(
        num_passages=config["retrieval"].get("num_wiki_passages", 3),
        llm_client=wiki_client,
    )
    wiki_contexts = {
        article.id: retriever.get_context(article) for article in top_articles
    }

    generator = NewsletterGenerator(newsletter_client)
    if newsletter_config.provider == "openai":
        try:
            newsletter_markdown = generator.generate_newsletter(
                top_articles, wiki_contexts
            )
        except RateLimitError as exc:
            print(
                f"OpenAI rate limit hit: {exc}. "
                "Try again later or reduce article count."
            )
            return
    else:
        newsletter_markdown = generator.generate_newsletter(
            top_articles, wiki_contexts
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()
    output_path = output_dir / f"newsletter_{today}.md"
    with open(output_path, "w", encoding="utf-8") as output_file:
        output_file.write(newsletter_markdown)
    print(f"Newsletter written to {output_path}")


if __name__ == "__main__":
    main()
