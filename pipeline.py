from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Sequence, Tuple, Dict

import logging
import math
import html

import feedparser
import wikipedia
from sentence_transformers import SentenceTransformer, util
import torch
import json
import re
import requests
import certifi


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


@dataclass
class Article:
    """Lightweight representation of an RSS news item."""
    id: str
    title: str
    source: str
    url: str
    published: datetime
    summary: str  # approximate article text from RSS


# ------------------------
# 1. NewsFetcher
# ------------------------

class NewsFetcher:
    def __init__(self, feed_urls: Sequence[str], max_total: int = 5):
        self.feed_urls = list(feed_urls)
        self.max_total = max_total
        self.last_results: List[Dict[str, str]] = []

    def _parse_time(self, entry) -> datetime:
        # Try to parse RSS published time; fall back to "now".
        if hasattr(entry, "published_parsed") and entry.published_parsed:
            tt = entry.published_parsed  # time.struct_time
            return datetime(
                tt.tm_year, tt.tm_mon, tt.tm_mday,
                tt.tm_hour, tt.tm_min, tt.tm_sec,
                tzinfo=timezone.utc,
            )
        return datetime.now(timezone.utc)

    def fetch(self) -> List[Article]:
        articles: List[Article] = []
        self.last_results = []

        for feed_url in self.feed_urls:
            logger.info(f"Fetching RSS feed: {feed_url}")
            parsed = None
            fetch_method = "requests"
            error = ""
            status = None

            headers = {
                "User-Agent": "ContextualNews/0.1 (+https://localhost)",
                "Accept": "application/rss+xml, application/xml;q=0.9, */*;q=0.8",
            }

            try:
                resp = requests.get(
                    feed_url,
                    headers=headers,
                    timeout=15,
                    verify=certifi.where(),
                )
                status = resp.status_code
                parsed = feedparser.parse(resp.content)
            except requests.RequestException as exc:
                error = str(exc)
                fetch_method = "feedparser"
                try:
                    parsed = feedparser.parse(feed_url, request_headers=headers)
                except Exception as exc2:
                    error = f"{error}; fallback error={exc2}"
                    parsed = feedparser.parse(b"")

            status = status if status is not None else getattr(parsed, "status", None)
            bozo = getattr(parsed, "bozo", False)
            bozo_exc = getattr(parsed, "bozo_exception", None)
            self.last_results.append(
                {
                    "url": feed_url,
                    "method": fetch_method,
                    "status": str(status) if status is not None else "unknown",
                    "entries": str(len(getattr(parsed, "entries", []))),
                    "bozo": str(bool(bozo)),
                    "error": error or (str(bozo_exc) if bozo_exc else ""),
                }
            )

            for entry in parsed.entries:
                if len(articles) >= self.max_total:
                    break

                article_id = getattr(entry, "id", None) or getattr(entry, "link", None)
                if not article_id:
                    continue

                summary = getattr(entry, "summary", "") or getattr(
                    entry, "description", ""
                )
                title = getattr(entry, "title", "")
                if not title and not summary:
                    continue

                published = self._parse_time(entry)

                source = parsed.feed.get("title", "Unknown")
                url = getattr(entry, "link", "")

                articles.append(
                    Article(
                        id=article_id,
                        title=title,
                        source=source,
                        url=url,
                        published=published,
                        summary=summary,
                    )
                )

        logger.info(f"Fetched {len(articles)} articles total.")
        return articles


# ------------------------
# 2. InterestMatcher
# ------------------------

class InterestMatcher:
    """
    Uses a sentence-transformers embedding (all-MiniLM-L6-v2)
    to compute cosine similarity between article text and a
    user interest description.
    """

    def __init__(self, interest_description: str):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.interest_description = interest_description

        logger.info("Encoding interest profile...")
        self.interest_embedding = self.model.encode(
            interest_description,
            convert_to_tensor=True,
            show_progress_bar=False,
        )
        if self.interest_embedding.ndim == 1:
            self.interest_embedding = self.interest_embedding.unsqueeze(0)

    def score(self, articles: Sequence[Article]) -> List[Tuple[Article, float]]:
        if not articles:
            return []

        ids = [a.id for a in articles]
        texts = [f"{a.title}\n\n{a.summary or ''}" for a in articles]

        # Compute embeddings for all articles directly to keep flow simple.
        article_embeddings = self.model.encode(
            texts,
            convert_to_tensor=True,
            show_progress_bar=False,
        )

        sims = util.cos_sim(article_embeddings, self.interest_embedding)  # (N, 1)
        sims = sims.squeeze(1)  # (N,)

        scores: List[Tuple[Article, float]] = []
        for article, s in zip(articles, sims):
            scores.append((article, float(s.item()) if isinstance(s, torch.Tensor) else float(s)))

        return scores


# ------------------------
# 3. Ranker
# ------------------------

class Ranker:
    """
    Combines interest similarity, recency, and source quality
    into a single ranking score.
    """

    def __init__(self):
        # Relative weights (tune as you like)
        self.w_interest = 0.6
        self.w_recency = 0.3
        self.w_source = 0.1

        # Rough source quality priors
        self.source_quality = {
            "reuters": 1.0,
            "associated press": 0.95,
            "ap news": 0.95,
            "guardian": 0.9,
        }

    def _recency_scores(self, articles: Sequence[Article]) -> Dict[str, float]:
        if not articles:
            return {}

        timestamps = [a.published.timestamp() for a in articles]
        min_t, max_t = min(timestamps), max(timestamps)
        span = max_t - min_t or 1.0

        recency: Dict[str, float] = {}
        for a in articles:
            # Normalize to [0,1]: newer -> closer to 1
            score = (a.published.timestamp() - min_t) / span
            recency[a.id] = float(score)
        return recency

    def _source_score(self, source: str) -> float:
        s = source.lower()
        for key, value in self.source_quality.items():
            if key in s:
                return value
        return 0.8  # default

    def rank(self, scored_articles: Sequence[Tuple[Article, float]]) -> List[Tuple[Article, float]]:
        if not scored_articles:
            return []

        articles = [a for a, _ in scored_articles]
        interest_map = {a.id: score for a, score in scored_articles}
        recency_map = self._recency_scores(articles)

        ranked: List[Tuple[Article, float]] = []
        for a in articles:
            s_interest = interest_map[a.id]
            s_recency = recency_map.get(a.id, 0.0)
            s_source = self._source_score(a.source)

            total = (
                self.w_interest * s_interest
                + self.w_recency * s_recency
                + self.w_source * s_source
            )
            ranked.append((a, total))

        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked


# ------------------------
# 4. WikipediaRetriever
# ------------------------

class WikipediaRetriever:
    """
    Retrieves Wikipedia passages for historical / background context.

    This retriever can use an LLM to generate focused Wikipedia search queries
    from an article's title and summary.
    """

    def __init__(self, num_passages: int = 3, llm_client=None):
        self.num_passages = num_passages
        wikipedia.set_lang("en")
        self.llm = llm_client
        self._max_query_len = 180

        # small set of stopwords retained for any lightweight fallback
        self._stopwords = {
            'the','and','for','with','that','this','from','were','was','are','but','have',
            'has','had','not','you','your','they','their','its','will','would','which',
            'about','into','over','after','before','between','among','during','against',
            'within','without','under','above','a','an','in','on','to','of','by','is','as'
        }

    def get_context(self, article: Article) -> List[str]:
        query = self._build_query_from_article(article)

        logger.info(f"Retrieving Wikipedia context for: {query!r}")
        contexts: List[str] = []
        try:
            hits = wikipedia.search(query, results=self.num_passages)
        except Exception as e:
            logger.warning(f"Wikipedia search failed for {query!r}: {e}")
            return []
        for title in hits[: self.num_passages]:
            try:
                page = wikipedia.page(title, auto_suggest=False)
                summary = page.summary
                if summary:
                    contexts.append(summary)
            except Exception as e:
                logger.warning(f"Failed to load page {title!r}: {e}")
                continue
        return contexts

    def _build_query_from_article(self, article: Article) -> str:
        """Generate a concise, focused Wikipedia query.

        If an LLM client was provided, ask it for a small JSON object that
        includes a short article summary and search queries. The summary is
        reused later in the newsletter; the queries are used immediately.
        Otherwise, fall back to a deterministic keyword-based query.
        """
        title = self._sanitize_text(article.title)
        summary = self._sanitize_text(article.summary or "")

        def fallback_query() -> str:
            # Prefer a clean title if available.
            if title:
                return title[: self._max_query_len]
            if summary:
                key_terms = self._extract_key_terms(summary, top_k=4)
                if key_terms:
                    return " ".join(key_terms)[: self._max_query_len]
                return summary[: self._max_query_len]
            return "news"

        if self.llm is None:
            return fallback_query()

        llm_summary_input = self._sanitize_summary_text(article.summary or "")
        prompt = (
            "Given the following news article title and body, return a JSON object "
            "of the form {\"summary\": \"...\", \"queries\": [\"...\"]}.\n"
            "Summary: 2–3 sentences, no bullets, no Markdown.\n"
            "Queries: each is 1–6 words, no punctuation, suitable for Wikipedia search.\n\n"
            f"Title: {title}\n\nBody: {llm_summary_input or 'None'}\n\n"
            "Respond with JSON only, no extra text.\n"
        )

        try:
            resp = self.llm.generate(
                prompt,
                system_prompt=(
                    "You are a helper that outputs ONLY valid JSON of the form "
                    "{\"summary\": \"...\", \"queries\": [\"...\"]}."
                ),
            )
            obj = json.loads(resp)
            llm_summary = obj.get("summary", "")
            if isinstance(llm_summary, str):
                llm_summary = self._sanitize_summary_text(llm_summary)
                if llm_summary:
                    article.summary = llm_summary
                    summary = self._sanitize_text(article.summary)

            queries = obj.get("queries", [])
            if not isinstance(queries, list):
                raise ValueError("queries is not a list")

            cleaned: List[str] = []
            for q in queries:
                if not isinstance(q, str):
                    continue
                q = self._sanitize_text(q)
                if not q:
                    continue
                # enforce simple, short queries
                if len(q.split()) > 6:
                    continue
                if ":" in q:
                    continue
                if "you are a helpful assistant" in q.lower():
                    continue
                cleaned.append(q)

            if not cleaned:
                return fallback_query()

            return cleaned[0][: self._max_query_len]
        except Exception as e:
            logger.debug(f"LLM JSON query generation failed: {e}")
            return fallback_query()

    def _sanitize_text(self, text: str) -> str:
        """Strip HTML tags/URLs and collapse whitespace for cleaner queries."""
        if not text:
            return ""
        cleaned = html.unescape(text)
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)
        cleaned = re.sub(r"http\S+", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        # truncate overly long strings to avoid Wikipedia search limits
        return cleaned[: self._max_query_len]

    def _sanitize_summary_text(self, text: str) -> str:
        """Clean summary text without aggressive truncation."""
        if not text:
            return ""
        cleaned = html.unescape(text)
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)
        cleaned = re.sub(r"http\S+", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned[: 1200]

    def _extract_key_terms(self, text: str, top_k: int = 5) -> List[str]:
        # simple RAKE-like extractor: split on stopwords/punctuation, score by frequency
        text_low = text.lower()
        # replace punctuation with spaces
        cleaned = re.sub(r"[^a-z0-9\s]", " ", text_low)
        tokens = cleaned.split()
        # filter tokens
        tokens = [t for t in tokens if len(t) > 2 and t not in self._stopwords and not t.isdigit()]
        if not tokens:
            return []
        freq: Dict[str, int] = {}
        for t in tokens:
            freq[t] = freq.get(t, 0) + 1

        # also consider common adjacent pairs (bigrams)
        bigrams: Dict[str, int] = {}
        toks = cleaned.split()
        for i in range(len(toks) - 1):
            a, b = toks[i], toks[i+1]
            if a in self._stopwords or b in self._stopwords:
                continue
            if len(a) <= 2 or len(b) <= 2:
                continue
            bg = f"{a} {b}"
            bigrams[bg] = bigrams.get(bg, 0) + 1

        # rank candidates by frequency and length
        candidates: List[Tuple[str, float]] = []
        for t, c in freq.items():
            score = c * (len(t) / 10.0)
            candidates.append((t, score))
        for bg, c in bigrams.items():
            score = c * (len(bg.split()) * 1.5)
            candidates.append((bg, score))

        candidates.sort(key=lambda x: x[1], reverse=True)
        seen = set()
        out: List[str] = []
        for cand, _ in candidates:
            if cand in seen:
                continue
            out.append(cand)
            seen.add(cand)
            if len(out) >= top_k:
                break
        return out


# ------------------------
# 5. NewsletterGenerator
# ------------------------

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from llm_client import LLMClient


class NewsletterGenerator:
    """
    Takes articles + retrieved Wikipedia passages, calls the LLM,
    and formats a multi-item newsletter.
    """

    SYSTEM_PROMPT = (
        "You are an expert newsletter editor. Given a current news article and historical background snippets, produce a concise, factual newsletter item that first presents a short article summary and then augments that summary with historical context relevant to understanding the story."
        "\n\nRequirements:\n"
        "1) Output MUST be Markdown with exactly two labeled sections in this order:\n"
        "   ### Article Summary\n"
        "   (1–2 short paragraphs focused on the current event, no background snippets verbatim)\n"
        "   ### Augmented Historical Context\n"
        "   (2–4 short bullet points that connect the provided historical snippets to the article and explain why the background matters)\n"
        "2) Do NOT re-print the raw Wikipedia passages; use them only to inform the Augmented Historical Context bullets.\n"
        "3) Be neutral, factual, and avoid speculation. Keep language concise.\n"
        "4) Return ONLY the two sections above and nothing else (no source lines, no extra explanation)."
    )

    def __init__(self, llm_client: "LLMClient"):
        self.llm = llm_client

    def _build_item_prompt(self, article: Article, wiki_passages: Sequence[str]) -> str:
        ctx_str = "\n\n---\n\n".join(wiki_passages) if wiki_passages else "None available."

        return f"""You are given a current news article and background context snippets (from Wikipedia).

    Current article:
    Title: {article.title}
    Source: {article.source}
    Published: {article.published.isoformat()}
    URL: {article.url}

    Body (from RSS):
    {article.summary}

    Background snippets (from Wikipedia):
    {ctx_str}

    Task:
    Using the Requirements described in the SYSTEM role, produce exactly two Markdown sections in this order:
    1) '### Article Summary' — 1–2 short paragraphs focused on the present event (do NOT reprint the background snippets verbatim).
    2) '### Augmented Historical Context' — 2–4 concise bullet points that explain how the background snippets inform or contextualize the article.

    Use the background snippets only as source material to craft the Augmented Historical Context bullets. Be concise, factual, and avoid speculation. Return only the two sections.
    """

    def generate_item(self, article: Article, wiki_passages: Sequence[str]) -> str:
        prompt = self._build_item_prompt(article, wiki_passages)
        return self.llm.generate(prompt, system_prompt=self.SYSTEM_PROMPT)

    def generate_newsletter(
        self,
        articles: Sequence[Article],
        wiki_contexts: Dict[str, Sequence[str]],
    ) -> str:
        lines = [
            "# Daily Contextual Newsletter",
            "",
            f"Generated on {datetime.now(timezone.utc).date().isoformat()}",
            "",
        ]

        for idx, article in enumerate(articles, start=1):
            ctx = wiki_contexts.get(article.id, [])
            logger.info(f"Generating newsletter item {idx}: {article.title!r}")
            summary = self.generate_item(article, ctx)
            lines.append(f"## {idx}. {article.title}")
            lines.append("")
            lines.append(f"*Source:* {article.source}")
            lines.append(f"*Published:* {article.published.isoformat()}")
            lines.append("")
            # The LLM now returns exactly two sections: Article Summary and
            # Augmented Historical Context. We include that output directly
            # (do not render raw Wikipedia snippets here).
            lines.append(summary)
            lines.append("")
            lines.append("---")
            lines.append("")

        return "\n".join(lines)
