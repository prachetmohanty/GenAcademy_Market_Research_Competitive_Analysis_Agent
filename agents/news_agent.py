"""
News & Sentiment Agent
-----------------------
Job: pull recent headlines (Google News RSS) and score sentiment (LLM with a
VADER fallback -- see tools/sentiment.py).
"""
from __future__ import annotations

from agents.state import AgentState
from tools import news_fetch
from tools.sentiment import analyze_sentiment


def fetch_news_node(state: AgentState) -> dict:
    company_name = state.get("company_name", "")
    warnings = list(state.get("warnings", []))
    if not company_name:
        return {}

    result = news_fetch.get_company_news(company_name, max_items=12)
    if not result.get("ok"):
        warnings.append(f"News fetch failed: {result.get('error')}")
    return {"news_articles": result.get("articles", []), "warnings": warnings}


def analyze_sentiment_node(state: AgentState) -> dict:
    company_name = state.get("company_name", "")
    articles = state.get("news_articles", [])
    sentiment = analyze_sentiment(company_name, articles)
    return {"sentiment": sentiment}
