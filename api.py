from typing import Any
import re
from datetime import datetime
import time
from pathlib import Path
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import yaml

from pipeline import NewsFetcher, InterestMatcher, Ranker, WikipediaRetriever, NewsletterGenerator
from llm_client import LLMClient, LLMConfig
from openai import RateLimitError
from dotenv import load_dotenv

import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class GenerateRequest(BaseModel):
    interest_profile: str = Field(...)
    num_top_articles: int = Field(5, ge=1, le=15)
    num_wiki_passages: int = Field(3, ge=0, le=10)


class GenerateResponse(BaseModel):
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


def _build_llm_config(section: dict, default_provider: str = "openai") -> LLMConfig:
    provider = section.get("provider", default_provider).lower()
    model_name = section.get("openai_model") or section.get("model") or section.get("llama_model_path") or ""
    return LLMConfig(
        provider=provider,
        model=model_name,
        model_path=section.get("llama_model_path"),
        temperature=section.get("temperature", 0.3),
        max_tokens=section.get("max_tokens", 600),
    )


@app.on_event("startup")
def startup():
    cfg = load_config()
    load_dotenv()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    newsletter_cfg = _build_llm_config(cfg.get("llm", {}))
    wiki_cfg = _build_llm_config(cfg.get("llm_wiki", cfg.get("llm", {})))
    _STATE["newsletter_client"] = LLMClient(newsletter_cfg)
    _STATE["wiki_client"] = LLMClient(wiki_cfg)
    _STATE["provider"] = newsletter_cfg.provider
    _STATE["cfg"] = cfg


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    cfg = _STATE["cfg"]
    newsletter_client = _STATE["newsletter_client"]
    wiki_client = _STATE["wiki_client"]
    provider = _STATE["provider"]
    logger.info(
        "Generate requested: interest_profile=%r, num_top_articles=%d, num_wiki_passages=%d, provider=%s",
        req.interest_profile,
        req.num_top_articles,
        req.num_wiki_passages,
        provider,
    )
    t0 = time.perf_counter()

    fetcher = NewsFetcher(cfg["rss_sources"], max_total=cfg["retrieval"].get("num_articles", 5))
    logger.info("Fetching RSS feeds (%d sources)...", len(cfg["rss_sources"]))
    articles = fetcher.fetch()
    logger.info("Fetched %d article(s) in %.2fs.", len(articles), time.perf_counter() - t0)
    if not articles:
        logger.warning("No RSS articles fetched.")
        lines = [
            "No articles fetched. RSS fetch details:",
            "",
        ]
        for info in fetcher.last_results:
            detail = (
                f"- {info.get('url')} (method={info.get('method')}, "
                f"status={info.get('status')}, entries={info.get('entries')}, bozo={info.get('bozo')})"
            )
            if info.get("error"):
                detail += f" error={info.get('error')}"
            lines.append(detail)
        return {"markdown": "\n".join(lines)}

    t_match = time.perf_counter()
    matcher = InterestMatcher(req.interest_profile)
    scored = matcher.score(articles)
    logger.info("Scored %d article(s) in %.2fs.", len(scored), time.perf_counter() - t_match)
    if not scored:
        logger.info("No articles scored; returning latest.")
        top_articles = articles[: req.num_top_articles]
    else:
        ranked = Ranker().rank(scored)
        top_articles = [article for article, _ in ranked[: req.num_top_articles]]
    logger.info("Selected %d article(s) for rendering.", len(top_articles))
    t_wiki = time.perf_counter()
    retriever = WikipediaRetriever(num_passages=req.num_wiki_passages, llm_client=wiki_client)
    wiki_contexts = {a.id: retriever.get_context(a) for a in top_articles}
    logger.info("Retrieved Wikipedia context in %.2fs.", time.perf_counter() - t_wiki)
    generator = NewsletterGenerator(newsletter_client)
    try:
        t_gen = time.perf_counter()
        markdown = generator.generate_newsletter(top_articles, wiki_contexts)
        logger.info("Generated newsletter in %.2fs.", time.perf_counter() - t_gen)
    except RateLimitError as exc:
        logger.warning("OpenAI rate limit hit: %s", exc)
        markdown = f"OpenAI rate limit hit: {exc}"

    out_dir = Path(cfg.get("llm", {}).get("output_dir", "output"))
    out_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    slug_base = re.sub(r"[^a-zA-Z0-9]+", "-", req.interest_profile.strip().lower())
    slug = slug_base.strip("-")[:40] or "topic"
    timestamp = now.strftime("%Y-%m-%d_%H-%M-%S")
    out_path = out_dir / f"newsletter_{timestamp}_{slug}.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(markdown)
    logger.info("Newsletter written to %s", out_path)
    logger.info("Total generation time: %.2fs.", time.perf_counter() - t0)

    return {"markdown": markdown}
