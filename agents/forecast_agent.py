"""
Forecast Agent
--------------
Job: take the statistical trend forecast computed in the Data Agent
(tools/forecasting.py) and produce a short, plain-English narrative around
it -- what the trend says, what's driving recent volatility per the news, and
explicit caveats. The actual number-crunching is deterministic math, not an
LLM hallucination; the LLM only narrates and contextualizes it.

Always includes a disclaimer: this is a trend projection for research
context, not investment advice, and Claude/this app are not financial
advisors.
"""
from __future__ import annotations

from agents.formatting import format_news
from agents.state import AgentState
from config import active_llm_key_env_var
from tools.llm_client import chat_safe

FORECAST_PROMPT = """You are an equity research analyst writing a short forecast commentary for
{company} ({ticker}).

A simple statistical model (linear trend on log price + historical
volatility band) produced this projection -- NOT a prediction guarantee:
- Last price: {last_price}
- 30-trading-day trend-implied change: {horizon_change_pct}%
- Annualized trend: {annualized_trend_pct}%
- Recent daily volatility: {daily_volatility_pct}%

Recent news headlines for context (do not treat as proof of causation):
{news}

Write 3-4 sentences: (1) state what the trend line is showing in plain
English, (2) note 1-2 factors from the news/data that could support or
contradict that trend continuing, (3) end with an explicit caveat that this
is a simple statistical projection for research purposes, not investment
advice, and that markets can change direction without warning."""


def generate_forecast_commentary_node(state: AgentState) -> dict:
    forecast = state.get("forecast", {})
    warnings = list(state.get("warnings", []))
    if not forecast.get("ok"):
        return {"forecast_commentary": "Forecast unavailable: insufficient price history."}

    data = forecast["data"]
    news_str = format_news(state.get("news_articles", []), limit=6)

    prompt = FORECAST_PROMPT.format(
        company=state.get("company_name", "the company"),
        ticker=state.get("ticker", ""),
        last_price=data["last_price"],
        horizon_change_pct=data["horizon_change_pct"],
        annualized_trend_pct=data["annualized_trend_pct"],
        daily_volatility_pct=data["daily_volatility_pct"],
        news=news_str,
    )
    fallback = (
        f"Statistical trend only (LLM commentary unavailable): the 30-day trend-implied change is "
        f"{data['horizon_change_pct']}% (annualized {data['annualized_trend_pct']}%), with recent daily "
        f"volatility of {data['daily_volatility_pct']}%. This is a simple statistical projection, not investment advice."
    )
    commentary, ok = chat_safe(
        prompt,
        system="You are a cautious, data-grounded equity research analyst. Never give buy/sell advice.",
        fallback=fallback,
    )
    if not ok:
        warnings.append(f"Forecast narrative used a fallback template -- LLM call failed (check {active_llm_key_env_var()}).")
    return {"forecast_commentary": commentary, "warnings": warnings}
