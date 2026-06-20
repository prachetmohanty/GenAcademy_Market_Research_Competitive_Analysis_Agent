"""
Data Agent
----------
Job: everything that is pure data retrieval / computation, no LLM calls.
Split into clearly named functions (rather than one giant node) so the graph
can show granular progress in the Streamlit UI and so a failure in one part
(say, competitor data) doesn't block the others.
"""
from __future__ import annotations

from agents.state import AgentState
from tools import market_data, universe
from tools.forecasting import forecast_trend


def fetch_fundamentals_node(state: AgentState) -> dict:
    ticker = state.get("ticker", "")
    errors = list(state.get("errors", []))
    if not ticker:
        return {}
    fundamentals = market_data.get_fundamentals(ticker)
    if not fundamentals.get("ok"):
        errors.append(f"Fundamentals lookup failed for {ticker}: {fundamentals.get('error')}")
    return {"fundamentals": fundamentals, "errors": errors}


def discover_competitors_node(state: AgentState) -> dict:
    ticker = state.get("ticker", "")
    industry = state.get("industry", "")
    n = state.get("num_competitors", 4)
    warnings = list(state.get("warnings", []))

    if not ticker:
        return {}

    peers = universe.peers_in_industry(ticker, industry, n=n) if industry and industry != "Unknown" else []
    if not peers:
        warnings.append(
            f"No peers found in local universe for industry '{industry}'. "
            "Comparison and competitor sections will be limited."
        )
    return {"competitors": peers, "warnings": warnings}


def fetch_competitor_data_node(state: AgentState) -> dict:
    competitors = state.get("competitors", [])
    errors = list(state.get("errors", []))
    if not competitors:
        return {"competitor_fundamentals": []}

    results = []
    for tk in competitors:
        data = market_data.get_fundamentals(tk)
        if not data.get("ok"):
            errors.append(f"Competitor data fetch failed for {tk}: {data.get('error')}")
        results.append(data)
    return {"competitor_fundamentals": results, "errors": errors}


def fetch_price_history_node(state: AgentState) -> dict:
    ticker = state.get("ticker", "")
    errors = list(state.get("errors", []))
    if not ticker:
        return {}
    history = market_data.get_price_history(ticker, period="1y", interval="1d")
    if not history.get("ok"):
        errors.append(f"Price history fetch failed for {ticker}: {history.get('error')}")
        return {"price_history": None, "errors": errors}
    return {"price_history": history["data"], "errors": errors}


def compute_forecast_node(state: AgentState) -> dict:
    price_history = state.get("price_history")
    warnings = list(state.get("warnings", []))
    if price_history is None or getattr(price_history, "empty", True):
        warnings.append("Skipped forecast -- no price history available.")
        return {"forecast": {"ok": False, "error": "no price history"}, "warnings": warnings}

    result = forecast_trend(price_history, horizon_days=30)
    if not result["ok"]:
        warnings.append(f"Forecast skipped: {result['error']}")
    return {"forecast": result, "warnings": warnings}
