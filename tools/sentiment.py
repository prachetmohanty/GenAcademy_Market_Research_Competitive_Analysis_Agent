"""
Sentiment scoring for news headlines.

Two layers:
  1. VADER (vaderSentiment) -- instant, free, no LLM call. Used as a fast
     baseline and as the fallback if the LLM call fails.
  2. LLM (Groq/Nebius, see config.py) -- classifies each headline as positive/neutral/negative
     with a one-line reason, tuned for financial/business news nuance that
     VADER's general-purpose lexicon misses (e.g. "profit falls less than
     expected" reading as negative when it's actually a mild positive).
"""
from __future__ import annotations

import logging

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from tools.llm_client import chat_json

logger = logging.getLogger(__name__)
_vader = SentimentIntensityAnalyzer()


def _vader_label(headline: str) -> dict:
    scores = _vader.polarity_scores(headline)
    compound = scores["compound"]
    if compound >= 0.05:
        label = "positive"
    elif compound <= -0.05:
        label = "negative"
    else:
        label = "neutral"
    return {"label": label, "score": round(compound, 3), "reason": "VADER lexicon score (fallback)"}


def score_headlines_vader(headlines: list[str]) -> list[dict]:
    return [{"headline": h, **_vader_label(h)} for h in headlines]


def score_headlines_llm(company_name: str, headlines: list[str]) -> list[dict] | None:
    if not headlines:
        return []
    numbered = "\n".join(f"{i+1}. {h}" for i, h in enumerate(headlines))
    prompt = f"""You are a financial news analyst. Classify the sentiment of each headline
below as it relates to {company_name} as an investment/business, from the
perspective of someone evaluating the company's prospects.

Headlines:
{numbered}

Return a JSON object: {{"items": [{{"index": 1, "label": "positive|neutral|negative",
"score": -1.0 to 1.0, "reason": "one short phrase"}}, ...]}}
One item per headline, in the same order, same count as headlines given."""
    result = chat_json(prompt, system="You are a precise, concise financial sentiment classifier.")
    items = result.get("items")
    if not items or len(items) != len(headlines):
        return None
    out = []
    for h, item in zip(headlines, items):
        out.append(
            {
                "headline": h,
                "label": item.get("label", "neutral"),
                "score": item.get("score", 0.0),
                "reason": item.get("reason", ""),
            }
        )
    return out


def analyze_sentiment(company_name: str, articles: list[dict]) -> dict:
    """
    Scores each article's headline, tries the LLM first for nuance and falls
    back to VADER (per-article) if the LLM call/parse fails -- so sentiment
    is always available even if the LLM hiccups.
    """
    headlines = [a["title"] for a in articles if a.get("title")]
    if not headlines:
        return {"overall_label": "neutral", "overall_score": 0.0, "items": [], "method": "none"}

    llm_items = None
    try:
        llm_items = score_headlines_llm(company_name, headlines)
    except Exception as exc:  # noqa: BLE001
        logger.warning("LLM sentiment scoring failed: %s", exc)

    if llm_items:
        items, method = llm_items, "llm"
    else:
        items, method = score_headlines_vader(headlines), "vader_fallback"

    scores = [i["score"] for i in items]
    overall_score = round(sum(scores) / len(scores), 3) if scores else 0.0
    if overall_score >= 0.1:
        overall_label = "positive"
    elif overall_score <= -0.1:
        overall_label = "negative"
    else:
        overall_label = "neutral"

    pos = sum(1 for i in items if i["label"] == "positive")
    neg = sum(1 for i in items if i["label"] == "negative")
    neu = len(items) - pos - neg

    return {
        "overall_label": overall_label,
        "overall_score": overall_score,
        "counts": {"positive": pos, "neutral": neu, "negative": neg},
        "items": items,
        "method": method,
    }
