"""
Market data access layer -- yfinance only (per project decision: free public
APIs, no broker login required). Every public function:
  - never raises out to the caller (agents need graceful degradation)
  - returns a dict/DataFrame plus an "ok" flag and an "error" message so the
    UI and the LLM agents can both react sensibly to missing data
"""
from __future__ import annotations

import logging
from typing import Any

import pandas as pd
import yfinance as yf
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

# Fields we try to pull from yfinance's `.info` / `fast_info`. yfinance's
# coverage varies ticker to ticker, so every read is defensive (.get with a
# None default) -- a missing ratio should never crash the pipeline.
_FUNDAMENTAL_FIELDS = {
    "longName": "name",
    "sector": "sector",
    "industry": "industry",
    "marketCap": "market_cap",
    "currentPrice": "current_price",
    "trailingPE": "pe_ratio",
    "forwardPE": "forward_pe",
    "priceToBook": "price_to_book",
    "returnOnEquity": "roe",
    "returnOnAssets": "roa",
    "debtToEquity": "debt_to_equity",
    "profitMargins": "net_margin",
    "operatingMargins": "operating_margin",
    "revenueGrowth": "revenue_growth",
    "earningsGrowth": "earnings_growth",
    "dividendYield": "dividend_yield",  # NOTE: yfinance has changed this between a fraction
                                         # (0.018 = 1.8%) and a pre-multiplied percent (1.8)
                                         # across versions -- spot-check against the pinned
                                         # yfinance version in requirements.txt if dividend
                                         # yields in the UI look off by 100x.
    "beta": "beta",
    "fiftyTwoWeekHigh": "week52_high",
    "fiftyTwoWeekLow": "week52_low",
    "totalRevenue": "total_revenue",
    "netIncomeToCommon": "net_income",
    "freeCashflow": "free_cash_flow",
    "totalDebt": "total_debt",
    "totalCash": "total_cash",
    "fullTimeEmployees": "employees",
    "longBusinessSummary": "business_summary",
    "website": "website",
}


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=6))
def _fetch_info(ticker: str) -> dict[str, Any]:
    t = yf.Ticker(ticker)
    info = t.info or {}
    if not info or info.get("regularMarketPrice") is None and info.get("currentPrice") is None:
        # yfinance sometimes returns a near-empty dict for de-listed/typo'd
        # tickers instead of raising -- treat that as a soft failure.
        if len(info) < 3:
            raise ValueError(f"No data returned for ticker '{ticker}'")
    return info


def get_fundamentals(ticker: str) -> dict[str, Any]:
    """Returns a normalized fundamentals dict. Always includes 'ok' and 'error'."""
    result: dict[str, Any] = {"ticker": ticker.upper(), "ok": False, "error": None}
    try:
        info = _fetch_info(ticker)
        for src_key, dst_key in _FUNDAMENTAL_FIELDS.items():
            result[dst_key] = info.get(src_key)
        result["ok"] = True
    except Exception as exc:  # noqa: BLE001 -- intentionally broad, this is a boundary
        logger.warning("get_fundamentals(%s) failed: %s", ticker, exc)
        result["error"] = str(exc)
    return result


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=6))
def _fetch_history(ticker: str, period: str, interval: str) -> pd.DataFrame:
    t = yf.Ticker(ticker)
    hist = t.history(period=period, interval=interval)
    if hist is None or hist.empty:
        raise ValueError(f"No price history for ticker '{ticker}'")
    return hist


def get_price_history(ticker: str, period: str = "1y", interval: str = "1d") -> dict[str, Any]:
    """Returns {'ok', 'error', 'data': DataFrame with Date index + OHLCV}."""
    try:
        hist = _fetch_history(ticker, period, interval)
        return {"ok": True, "error": None, "data": hist}
    except Exception as exc:  # noqa: BLE001
        logger.warning("get_price_history(%s) failed: %s", ticker, exc)
        return {"ok": False, "error": str(exc), "data": pd.DataFrame()}


def resolve_ticker_via_yfinance(query: str) -> dict | None:
    """
    Last-resort resolution for companies not in the local seed universe
    (e.g. global tickers). Tries the raw query, then a '.NS' suffixed
    version, and accepts whichever returns usable fundamentals.
    """
    candidates = [query.strip().upper()]
    if not candidates[0].endswith(".NS"):
        candidates.append(f"{candidates[0]}.NS")
    for cand in candidates:
        data = get_fundamentals(cand)
        if data.get("ok") and data.get("name"):
            return data
    return None


def get_comparison_table(tickers: list[str]) -> pd.DataFrame:
    """Fetch fundamentals for several tickers and lay them out side by side for comparison views."""
    rows = []
    for tk in tickers:
        f = get_fundamentals(tk)
        rows.append(f)
    df = pd.DataFrame(rows)
    return df
