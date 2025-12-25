from typing import Any, Iterable
import html
import re

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import yaml

from pipeline import NewsFetcher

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

_SYNONYMS = {
    "environment": ["climate", "emissions", "pollution", "biodiversity", "conservation", "sustainability"],
    "climate": ["warming", "emissions", "carbon", "co2", "greenhouse"],
    "sports": ["sport", "game", "league", "tournament", "match", "championship", "season", "team"],
    "soccer": ["football", "fifa", "uefa", "premier", "la liga", "champions league"],
    "basketball": ["nba", "wnba", "ncaa", "playoffs"],
    "baseball": ["mlb", "world series"],
    "tennis": ["atp", "wta", "grand slam", "wimbledon", "us open", "french open", "australian open"],
}


def _stem_basic(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("es") and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and len(word) > 3:
        return word[:-1]
    if word.endswith("ing") and len(word) > 5:
        return word[:-3]
    if word.endswith("ed") and len(word) > 4:
        return word[:-2]
    return word


def _extract_keywords(text: str) -> list[str]:
    words = re.split(r"[^a-zA-Z0-9]+", text.lower())
    keywords = [w for w in words if len(w) >= 3]
    expanded: list[str] = []
    for w in keywords:
        expanded.append(w)
        expanded.append(_stem_basic(w))
        for syn in _SYNONYMS.get(w, []):
            expanded.append(syn)
    return sorted({k for k in expanded if k and len(k) >= 3})


def _strip_html(text: str) -> str:
    if not text:
        return ""
    cleaned = html.unescape(text)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _score_articles_by_interest(articles: Iterable, interest_profile: str):
    keywords = _extract_keywords(interest_profile)
    if not keywords:
        return []

    matches = []
    for article in articles:
        haystack = f"{article.title} {article.summary}".lower()
        score = sum(1 for k in keywords if k in haystack)
        if score:
            matches.append((article, score))
    matches.sort(key=lambda item: item[1], reverse=True)
    return [article for article, _ in matches]


def _render_rss_markdown(articles: list) -> str:
    lines = ["# Latest RSS Digest", ""]
    for idx, article in enumerate(articles, start=1):
        summary = _strip_html(article.summary)
        summary = summary[:400] + ("…" if len(summary) > 400 else "")
        lines.extend(
            [
                f"## {idx}. {article.title}",
                f"*Source:* {article.source}",
                f"*Published:* {article.published.isoformat()}",
                f"*Link:* {article.url}",
                "",
                summary or "_No summary available._",
                "",
            ]
        )
    return "\n".join(lines).strip()


@app.on_event("startup")
def startup():
    cfg = load_config()
    _STATE["cfg"] = cfg


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    cfg = _STATE["cfg"]
    logger.info("Generate requested: interest_profile=%r", req.interest_profile)

    fetcher = NewsFetcher(cfg["rss_sources"], max_total=cfg["retrieval"].get("num_articles", 5))
    articles = fetcher.fetch()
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

    matched = _score_articles_by_interest(articles, req.interest_profile)
    if not matched:
        logger.info("No articles matched interest profile.")
        top_articles = articles[: req.num_top_articles]
        markdown = _render_rss_markdown(top_articles)
        return {
            "markdown": (
                "No matches found for that topic. Showing the latest articles instead.\n\n"
                + markdown
            )
        }

    top_articles = matched[: req.num_top_articles]
    logger.info("Rendering %d article(s).", len(top_articles))
    markdown = _render_rss_markdown(top_articles)

    return {"markdown": markdown}
