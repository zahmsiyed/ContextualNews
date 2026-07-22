"""FastAPI interface for generating contextual news newsletters."""

import logging
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from openai import RateLimitError
from pydantic import BaseModel, Field

from config_helpers import build_llm_config as _build_llm_config
from config_helpers import load_config
from llm_client import LLMClient
from pipeline import (
    InterestMatcher,
    NewsletterGenerator,
    NewsFetcher,
    Ranker,
    WikipediaRetriever,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class GenerateRequest(BaseModel):
    """User-controlled inputs for one newsletter generation request."""

    interest_profile: str = Field(...)
    num_top_articles: int = Field(5, ge=1, le=15)
    num_wiki_passages: int = Field(3, ge=0, le=10)


class GenerateResponse(BaseModel):
    """Markdown returned to the browser client."""

    markdown: str


app = FastAPI(title="Contextual News API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_STATE: dict[str, Any] = {}


@app.on_event("startup")
def startup() -> None:
    """Load configuration and initialize reusable LLM clients once."""

    config = load_config()
    load_dotenv()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    newsletter_config = _build_llm_config(config.get("llm", {}))
    wiki_config = _build_llm_config(
        config.get("llm_wiki", config.get("llm", {}))
    )
    _STATE["newsletter_client"] = LLMClient(newsletter_config)
    _STATE["wiki_client"] = LLMClient(wiki_config)
    _STATE["provider"] = newsletter_config.provider
    _STATE["cfg"] = config


@app.get("/health")
def health() -> dict[str, bool]:
    """Return a lightweight liveness response."""

    return {"ok": True}


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest) -> dict[str, str]:
    """Run the news pipeline for a supplied interest profile."""

    config = _STATE["cfg"]
    newsletter_client = _STATE["newsletter_client"]
    wiki_client = _STATE["wiki_client"]
    provider = _STATE["provider"]
    logger.info(
        "Generate requested: interest_profile=%r, num_top_articles=%d, "
        "num_wiki_passages=%d, provider=%s",
        req.interest_profile,
        req.num_top_articles,
        req.num_wiki_passages,
        provider,
    )
    started_at = time.perf_counter()

    fetcher = NewsFetcher(
        config["rss_sources"],
        max_total=config["retrieval"].get("num_articles", 5),
    )
    logger.info("Fetching RSS feeds (%d sources)...", len(config["rss_sources"]))
    articles = fetcher.fetch()
    logger.info(
        "Fetched %d article(s) in %.2fs.",
        len(articles),
        time.perf_counter() - started_at,
    )
    if not articles:
        logger.warning("No RSS articles fetched.")
        diagnostic_lines = [
            "No articles fetched. RSS fetch details:",
            "",
        ]
        for info in fetcher.last_results:
            detail = (
                f"- {info.get('url')} (method={info.get('method')}, "
                f"status={info.get('status')}, entries={info.get('entries')}, "
                f"bozo={info.get('bozo')})"
            )
            if info.get("error"):
                detail += f" error={info.get('error')}"
            diagnostic_lines.append(detail)
        # Operational failures are returned as Markdown for the existing UI.
        return {"markdown": "\n".join(diagnostic_lines)}

    matching_started_at = time.perf_counter()
    matcher = InterestMatcher(req.interest_profile)
    scored_articles = matcher.score(articles)
    logger.info(
        "Scored %d article(s) in %.2fs.",
        len(scored_articles),
        time.perf_counter() - matching_started_at,
    )
    if not scored_articles:
        logger.info("No articles scored; returning latest.")
        top_articles = articles[: req.num_top_articles]
    else:
        ranked_articles = Ranker().rank(scored_articles)
        top_articles = [
            article
            for article, _score in ranked_articles[: req.num_top_articles]
        ]
    logger.info("Selected %d article(s) for rendering.", len(top_articles))

    wiki_started_at = time.perf_counter()
    retriever = WikipediaRetriever(
        num_passages=req.num_wiki_passages,
        llm_client=wiki_client,
    )
    wiki_contexts = {
        article.id: retriever.get_context(article) for article in top_articles
    }
    logger.info(
        "Retrieved Wikipedia context in %.2fs.",
        time.perf_counter() - wiki_started_at,
    )

    generator = NewsletterGenerator(newsletter_client)
    try:
        generation_started_at = time.perf_counter()
        markdown = generator.generate_newsletter(top_articles, wiki_contexts)
        logger.info(
            "Generated newsletter in %.2fs.",
            time.perf_counter() - generation_started_at,
        )
    except RateLimitError as exc:
        logger.warning("OpenAI rate limit hit: %s", exc)
        # Preserve the endpoint's 200/Markdown error contract for the frontend.
        markdown = f"OpenAI rate limit hit: {exc}"

    output_dir = Path(config.get("llm", {}).get("output_dir", "output"))
    output_dir.mkdir(parents=True, exist_ok=True)
    # Local wall-clock time is part of the existing output filename format.
    now = datetime.now()
    slug_base = re.sub(r"[^a-zA-Z0-9]+", "-", req.interest_profile.strip().lower())
    slug = slug_base.strip("-")[:40] or "topic"
    timestamp = now.strftime("%Y-%m-%d_%H-%M-%S")
    output_path = output_dir / f"newsletter_{timestamp}_{slug}.md"
    with open(output_path, "w", encoding="utf-8") as output_file:
        output_file.write(markdown)
    logger.info("Newsletter written to %s", output_path)
    logger.info(
        "Total generation time: %.2fs.",
        time.perf_counter() - started_at,
    )

    return {"markdown": markdown}
