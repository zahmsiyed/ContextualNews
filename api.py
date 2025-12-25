import os
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from openai import RateLimitError

import yaml

from llm_client import LLMClient, LLMConfig
from pipeline import NewsFetcher, InterestMatcher, Ranker, WikipediaRetriever, NewsletterGenerator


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


def _init_llm(cfg: dict) -> tuple[LLMClient, str]:
    load_dotenv()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    provider = cfg["llm"].get("provider", "openai").lower()
    model_name = cfg["llm"].get("openai_model") or cfg["llm"].get("model")

    llm_cfg = LLMConfig(
        provider=provider,
        model=model_name,
        model_path=cfg["llm"].get("llama_model_path"),
        temperature=cfg["llm"].get("temperature", 0.3),
        max_tokens=cfg["llm"].get("max_tokens", 600),
    )
    return LLMClient(llm_cfg), provider


@app.on_event("startup")
def startup():
    cfg = load_config()
    llm_client, provider = _init_llm(cfg)
    _STATE["cfg"] = cfg
    _STATE["llm_client"] = llm_client
    _STATE["provider"] = provider


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    cfg = _STATE["cfg"]
    llm_client = _STATE["llm_client"]
    provider = _STATE["provider"]

    fetcher = NewsFetcher(cfg["rss_sources"], max_total=cfg["retrieval"].get("num_articles", 5))
    articles = fetcher.fetch()
    if not articles:
        return {"markdown": "No articles fetched; check RSS URLs."}

    scored = InterestMatcher(req.interest_profile).score(articles)
    ranked = Ranker().rank(scored)
    top_articles = [a for (a, _) in ranked[: req.num_top_articles]]

    retriever = WikipediaRetriever(num_passages=req.num_wiki_passages, llm_client=llm_client)
    wiki_contexts = {a.id: retriever.get_context(a) for a in top_articles}

    generator = NewsletterGenerator(llm_client)
    try:
        md = generator.generate_newsletter(top_articles, wiki_contexts)
    except RateLimitError as e:
        md = f"OpenAI rate limit hit: {e}"

    return {"markdown": md}