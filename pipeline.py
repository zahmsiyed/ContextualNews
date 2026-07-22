"""Core stages for fetching, ranking, enriching, and rendering news."""

from __future__ import annotations

import html
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Dict, List, Sequence, Tuple

import certifi
import feedparser
import requests
from sentence_transformers import SentenceTransformer, util
import torch
import wikipedia

if TYPE_CHECKING:
    from llm_client import LLMClient


logger = logging.getLogger(__name__)
# Retain logging setup for scripts that import the pipeline directly.
logging.basicConfig(level=logging.INFO)


@dataclass
class Article:
    """A normalized RSS item used throughout the newsletter pipeline."""

    id: str
    title: str
    source: str
    url: str
    published: datetime
    summary: str  # approximate article text from RSS


class NewsFetcher:
    """Fetch and normalize articles from an ordered list of RSS feeds."""

    def __init__(self, feed_urls: Sequence[str], max_total: int = 5) -> None:
        self.feed_urls = list(feed_urls)
        self.max_total = max_total
        self.last_results: List[Dict[str, str]] = []

    def _parse_time(self, entry) -> datetime:
        """Parse an RSS publication timestamp, falling back to the current time."""

        if hasattr(entry, "published_parsed") and entry.published_parsed:
            published_time = entry.published_parsed
            return datetime(
                published_time.tm_year,
                published_time.tm_mon,
                published_time.tm_mday,
                published_time.tm_hour,
                published_time.tm_min,
                published_time.tm_sec,
                tzinfo=timezone.utc,
            )
        return datetime.now(timezone.utc)

    def fetch(self) -> List[Article]:
        """Return at most ``max_total`` articles, preserving feed order."""

        articles: List[Article] = []
        self.last_results = []

        for feed_url in self.feed_urls:
            logger.info("Fetching RSS feed: %s", feed_url)
            parsed = None
            fetch_method = "requests"
            error = ""
            status = None

            headers = {
                "User-Agent": "ContextualNews/0.1 (+https://localhost)",
                "Accept": "application/rss+xml, application/xml;q=0.9, */*;q=0.8",
            }

            try:
                response = requests.get(
                    feed_url,
                    headers=headers,
                    timeout=15,
                    verify=certifi.where(),
                )
                status = response.status_code
                parsed = feedparser.parse(response.content)
            except requests.RequestException as exc:
                error = str(exc)
                fetch_method = "feedparser"
                try:
                    parsed = feedparser.parse(feed_url, request_headers=headers)
                except Exception as fallback_exc:
                    error = f"{error}; fallback error={fallback_exc}"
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
                # The cap is global and intentionally favors earlier feeds.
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

        logger.info("Fetched %d articles total.", len(articles))
        return articles


class InterestMatcher:
    """Score articles against an interest profile using sentence embeddings."""

    EMBEDDING_MODEL = "all-MiniLM-L6-v2"

    def __init__(self, interest_description: str) -> None:
        self.model = SentenceTransformer(self.EMBEDDING_MODEL)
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
        """Return each article paired with its cosine-similarity score."""

        if not articles:
            return []

        texts = [
            f"{article.title}\n\n{article.summary or ''}" for article in articles
        ]

        article_embeddings = self.model.encode(
            texts,
            convert_to_tensor=True,
            show_progress_bar=False,
        )

        similarities = util.cos_sim(
            article_embeddings, self.interest_embedding
        )  # shape: (articles, 1)
        similarities = similarities.squeeze(1)

        scores: List[Tuple[Article, float]] = []
        for article, similarity in zip(articles, similarities):
            numeric_score = (
                float(similarity.item())
                if isinstance(similarity, torch.Tensor)
                else float(similarity)
            )
            scores.append((article, numeric_score))

        return scores


class Ranker:
    """Combine interest, relative recency, and source-quality scores."""

    def __init__(self) -> None:
        # These public attributes remain easy to tune for experiments.
        self.w_interest = 0.6
        self.w_recency = 0.3
        self.w_source = 0.1

        self.source_quality = {
            "reuters": 1.0,
            "associated press": 0.95,
            "ap news": 0.95,
            "guardian": 0.9,
        }

    def _recency_scores(self, articles: Sequence[Article]) -> Dict[str, float]:
        """Normalize publication times relative to the supplied article set."""

        if not articles:
            return {}

        timestamps = [article.published.timestamp() for article in articles]
        earliest, latest = min(timestamps), max(timestamps)
        span = latest - earliest or 1.0

        recency: Dict[str, float] = {}
        for article in articles:
            score = (article.published.timestamp() - earliest) / span
            recency[article.id] = float(score)
        return recency

    def _source_score(self, source: str) -> float:
        """Look up a source prior using a case-insensitive substring match."""

        normalized_source = source.lower()
        for key, value in self.source_quality.items():
            if key in normalized_source:
                return value
        return 0.8

    def rank(
        self, scored_articles: Sequence[Tuple[Article, float]]
    ) -> List[Tuple[Article, float]]:
        """Return articles ordered by descending weighted score."""

        if not scored_articles:
            return []

        articles = [article for article, _score in scored_articles]
        interest_map = {
            article.id: score for article, score in scored_articles
        }
        recency_map = self._recency_scores(articles)

        ranked: List[Tuple[Article, float]] = []
        for article in articles:
            interest_score = interest_map[article.id]
            recency_score = recency_map.get(article.id, 0.0)
            source_score = self._source_score(article.source)

            total = (
                self.w_interest * interest_score
                + self.w_recency * recency_score
                + self.w_source * source_score
            )
            ranked.append((article, total))

        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked


class WikipediaRetriever:
    """Retrieve historical context for an article from Wikipedia.

    When an LLM client is available, it creates a focused search query and a
    concise article summary before the Wikipedia lookup. Otherwise, the
    retriever falls back to deterministic title and keyword extraction.
    """

    def __init__(
        self,
        num_passages: int = 3,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.num_passages = num_passages
        wikipedia.set_lang("en")
        self.llm = llm_client
        self._max_query_len = 180

        # Kept local because these terms are only used by the query fallback.
        self._stopwords = {
            "the",
            "and",
            "for",
            "with",
            "that",
            "this",
            "from",
            "were",
            "was",
            "are",
            "but",
            "have",
            "has",
            "had",
            "not",
            "you",
            "your",
            "they",
            "their",
            "its",
            "will",
            "would",
            "which",
            "about",
            "into",
            "over",
            "after",
            "before",
            "between",
            "among",
            "during",
            "against",
            "within",
            "without",
            "under",
            "above",
            "a",
            "an",
            "in",
            "on",
            "to",
            "of",
            "by",
            "is",
            "as",
        }

    def get_context(self, article: Article) -> List[str]:
        """Return summaries for the best matching Wikipedia pages."""

        query = self._build_query_from_article(article)

        logger.info("Retrieving Wikipedia context for: %r", query)
        contexts: List[str] = []
        try:
            hits = wikipedia.search(query, results=self.num_passages)
        except Exception as exc:
            # A failed enrichment should not prevent the article from rendering.
            logger.warning("Wikipedia search failed for %r: %s", query, exc)
            return []
        for title in hits[: self.num_passages]:
            try:
                page = wikipedia.page(title, auto_suggest=False)
                summary = page.summary
                if summary:
                    contexts.append(summary)
            except Exception as exc:
                logger.warning("Failed to load page %r: %s", title, exc)
                continue
        return contexts

    def _build_query_from_article(self, article: Article) -> str:
        """Generate a concise, focused Wikipedia query.

        The LLM response also replaces ``article.summary`` so the concise
        version is reused by newsletter generation. Invalid output falls back
        to a deterministic query.
        """

        title = self._sanitize_text(article.title)
        summary = self._sanitize_text(article.summary or "")

        def fallback_query() -> str:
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
            "Queries: each is 1–6 words, no punctuation, suitable for "
            "Wikipedia search.\n\n"
            f"Title: {title}\n\nBody: {llm_summary_input or 'None'}\n\n"
            "Respond with JSON only, no extra text.\n"
        )

        try:
            response = self.llm.generate(
                prompt,
                system_prompt=(
                    "You are a helper that outputs ONLY valid JSON of the form "
                    "{\"summary\": \"...\", \"queries\": [\"...\"]}."
                ),
            )
            response_data = json.loads(response)
            llm_summary = response_data.get("summary", "")
            if isinstance(llm_summary, str):
                llm_summary = self._sanitize_summary_text(llm_summary)
                if llm_summary:
                    # This mutation intentionally feeds the concise text into
                    # the later newsletter-generation stage.
                    article.summary = llm_summary
                    summary = self._sanitize_text(article.summary)

            queries = response_data.get("queries", [])
            if not isinstance(queries, list):
                raise ValueError("queries is not a list")

            cleaned_queries: List[str] = []
            for query_candidate in queries:
                if not isinstance(query_candidate, str):
                    continue
                query_candidate = self._sanitize_text(query_candidate)
                if not query_candidate:
                    continue
                if len(query_candidate.split()) > 6:
                    continue
                if ":" in query_candidate:
                    continue
                if "you are a helpful assistant" in query_candidate.lower():
                    continue
                cleaned_queries.append(query_candidate)

            if not cleaned_queries:
                return fallback_query()

            return cleaned_queries[0][: self._max_query_len]
        except Exception as exc:
            logger.debug("LLM JSON query generation failed: %s", exc)
            return fallback_query()

    def _sanitize_text(self, text: str) -> str:
        """Strip HTML tags/URLs and collapse whitespace for cleaner queries."""

        if not text:
            return ""
        cleaned = html.unescape(text)
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)
        cleaned = re.sub(r"http\S+", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        # Wikipedia searches become unreliable with article-length input.
        return cleaned[: self._max_query_len]

    def _sanitize_summary_text(self, text: str) -> str:
        """Clean summary text while retaining enough detail for the LLM."""

        if not text:
            return ""
        cleaned = html.unescape(text)
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)
        cleaned = re.sub(r"http\S+", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned[: 1200]

    def _extract_key_terms(self, text: str, top_k: int = 5) -> List[str]:
        """Extract simple frequency-ranked terms for a query fallback."""

        normalized_text = text.lower()
        cleaned = re.sub(r"[^a-z0-9\s]", " ", normalized_text)
        tokens = cleaned.split()
        tokens = [
            token
            for token in tokens
            if len(token) > 2
            and token not in self._stopwords
            and not token.isdigit()
        ]
        if not tokens:
            return []
        frequencies: Dict[str, int] = {}
        for token in tokens:
            frequencies[token] = frequencies.get(token, 0) + 1

        bigrams: Dict[str, int] = {}
        all_tokens = cleaned.split()
        for index in range(len(all_tokens) - 1):
            first, second = all_tokens[index], all_tokens[index + 1]
            if first in self._stopwords or second in self._stopwords:
                continue
            if len(first) <= 2 or len(second) <= 2:
                continue
            bigram = f"{first} {second}"
            bigrams[bigram] = bigrams.get(bigram, 0) + 1

        candidates: List[Tuple[str, float]] = []
        for token, count in frequencies.items():
            score = count * (len(token) / 10.0)
            candidates.append((token, score))
        for bigram, count in bigrams.items():
            score = count * (len(bigram.split()) * 1.5)
            candidates.append((bigram, score))

        candidates.sort(key=lambda item: item[1], reverse=True)
        seen: set[str] = set()
        selected_terms: List[str] = []
        for candidate, _score in candidates:
            if candidate in seen:
                continue
            selected_terms.append(candidate)
            seen.add(candidate)
            if len(selected_terms) >= top_k:
                break
        return selected_terms


class NewsletterGenerator:
    """Generate and assemble Markdown items for a contextual newsletter."""

    SYSTEM_PROMPT = (
        "You are an expert newsletter editor. Given a current news article and "
        "historical background snippets, produce a concise, factual newsletter "
        "item that first presents a short article summary and then augments that "
        "summary with historical context relevant to understanding the story."
        "\n\nRequirements:\n"
        "1) Output MUST be Markdown with exactly two labeled sections in this order:\n"
        "   ### Article Summary\n"
        "   (1–2 short paragraphs focused on the current event, no background "
        "snippets verbatim)\n"
        "   ### Augmented Historical Context\n"
        "   (2–4 short bullet points that connect the provided historical snippets "
        "to the article and explain why the background matters)\n"
        "2) Do NOT re-print the raw Wikipedia passages; use them only to inform "
        "the Augmented Historical Context bullets.\n"
        "3) Be neutral, factual, and avoid speculation. Keep language concise.\n"
        "4) Return ONLY the two sections above and nothing else (no source lines, "
        "no extra explanation)."
    )

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm = llm_client

    def _build_item_prompt(
        self,
        article: Article,
        wiki_passages: Sequence[str],
    ) -> str:
        """Build the prompt for one article and its background passages."""

        context_text = (
            "\n\n---\n\n".join(wiki_passages)
            if wiki_passages
            else "None available."
        )

        return f"""You are given a current news article and background context snippets (from Wikipedia).

    Current article:
    Title: {article.title}
    Source: {article.source}
    Published: {article.published.isoformat()}
    URL: {article.url}

    Body (from RSS):
    {article.summary}

    Background snippets (from Wikipedia):
    {context_text}

    Task:
    Using the Requirements described in the SYSTEM role, produce exactly two Markdown sections in this order:
    1) '### Article Summary' — 1–2 short paragraphs focused on the present event (do NOT reprint the background snippets verbatim).
    2) '### Augmented Historical Context' — 2–4 concise bullet points that explain how the background snippets inform or contextualize the article.

    Use the background snippets only as source material to craft the Augmented Historical Context bullets. Be concise, factual, and avoid speculation. Return only the two sections.
    """

    def generate_item(self, article: Article, wiki_passages: Sequence[str]) -> str:
        """Generate the two Markdown sections for one article."""

        prompt = self._build_item_prompt(article, wiki_passages)
        return self.llm.generate(prompt, system_prompt=self.SYSTEM_PROMPT)

    def generate_newsletter(
        self,
        articles: Sequence[Article],
        wiki_contexts: Dict[str, Sequence[str]],
    ) -> str:
        """Assemble generated article sections into a complete newsletter."""

        lines = [
            "# Daily Contextual Newsletter",
            "",
            f"Generated on {datetime.now(timezone.utc).date().isoformat()}",
            "",
        ]

        for index, article in enumerate(articles, start=1):
            context = wiki_contexts.get(article.id, [])
            logger.info(
                "Generating newsletter item %d: %r", index, article.title
            )
            generated_sections = self.generate_item(article, context)
            lines.append(f"## {index}. {article.title}")
            lines.append("")
            lines.append(f"*Source:* {article.source}")
            lines.append(f"*Published:* {article.published.isoformat()}")
            lines.append("")
            # The generated sections already incorporate the background; raw
            # Wikipedia passages should not appear in the final newsletter.
            lines.append(generated_sections)
            lines.append("")
            lines.append("---")
            lines.append("")

        return "\n".join(lines)
