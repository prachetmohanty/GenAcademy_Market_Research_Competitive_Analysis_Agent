"""
News retrieval -- Google News RSS by default (free, no key required).
An optional NewsAPI.org fallback path exists for later extension but is
disabled unless USE_NEWSAPI_FALLBACK=true and NEWSAPI_KEY is set in .env.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from urllib.parse import quote_plus

import feedparser
import requests
from tenacity import retry, stop_after_attempt, wait_exponential

from config import settings

logger = logging.getLogger(__name__)

GOOGLE_NEWS_RSS = "https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=6))
def _fetch_google_news_rss(query: str, max_items: int) -> list[dict]:
    url = GOOGLE_NEWS_RSS.format(query=quote_plus(query))
    feed = feedparser.parse(url)
    if feed.bozo and not feed.entries:
        raise ValueError(f"Google News RSS parse failed for '{query}': {feed.bozo_exception}")
    items = []
    for entry in feed.entries[:max_items]:
        items.append(
            {
                "title": entry.get("title", "").strip(),
                "link": entry.get("link", ""),
                "published": entry.get("published", ""),
                "source": entry.get("source", {}).get("title", "") if entry.get("source") else "",
                "summary": entry.get("summary", "").strip(),
            }
        )
    return items


def _fetch_newsapi(query: str, max_items: int) -> list[dict]:
    if not (settings.use_newsapi_fallback and settings.newsapi_key):
        return []
    try:
        resp = requests.get(
            "https://newsapi.org/v2/everything",
            params={
                "q": query,
                "language": "en",
                "sortBy": "publishedAt",
                "pageSize": max_items,
                "from": (datetime.utcnow() - timedelta(days=14)).strftime("%Y-%m-%d"),
                "apiKey": settings.newsapi_key,
            },
            timeout=10,
        )
        resp.raise_for_status()
        articles = resp.json().get("articles", [])
        return [
            {
                "title": a.get("title", ""),
                "link": a.get("url", ""),
                "published": a.get("publishedAt", ""),
                "source": (a.get("source") or {}).get("name", ""),
                "summary": a.get("description", "") or "",
            }
            for a in articles
        ]
    except Exception as exc:  # noqa: BLE001
        logger.warning("NewsAPI fallback failed for '%s': %s", query, exc)
        return []


def get_company_news(company_name: str, max_items: int = 10) -> dict:
    """Returns {'ok', 'error', 'articles': [...]}."""
    try:
        articles = _fetch_google_news_rss(f"{company_name} stock OR company OR business", max_items)
        if not articles:
            articles = _fetch_newsapi(company_name, max_items)
        return {"ok": True, "error": None, "articles": articles}
    except Exception as exc:  # noqa: BLE001
        logger.warning("get_company_news(%s) failed: %s", company_name, exc)
        fallback = _fetch_newsapi(company_name, max_items)
        if fallback:
            return {"ok": True, "error": str(exc), "articles": fallback}
        return {"ok": False, "error": str(exc), "articles": []}
