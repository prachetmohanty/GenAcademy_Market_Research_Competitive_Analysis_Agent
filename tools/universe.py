"""
Local seed universe of NSE-listed companies (data/nse_universe_seed.csv).

This is intentionally a *static* fallback list, not a live screener. NSE's
official screening API requires browser-like session cookies and frequently
blocks server-side scraping, and there is no free, reliable "list companies by
sector" endpoint in yfinance. So we ship a curated seed list to:
  1. populate the Sector / Industry / Market-Cap-bucket dropdown slicers
  2. resolve a typed company name to a ticker
  3. find same-industry peers for competitor discovery

Live numbers (price, market cap, ratios, news) always come from yfinance at
request time -- the CSV only supplies the static classification (sector,
industry) and a rough size bucket used for filtering.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd
from rapidfuzz import process, fuzz

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "nse_universe_seed.csv"


@lru_cache(maxsize=1)
def load_universe() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["symbol"] = df["symbol"].str.upper().str.strip()
    return df


def sectors() -> list[str]:
    return sorted(load_universe()["sector"].unique().tolist())


def industries(sector: str | None = None) -> list[str]:
    df = load_universe()
    if sector:
        df = df[df["sector"] == sector]
    return sorted(df["industry"].unique().tolist())


def mcap_buckets() -> list[str]:
    # Fixed, sensible order rather than alphabetical.
    present = set(load_universe()["mcap_bucket"].unique().tolist())
    return [b for b in ["Large", "Mid", "Small"] if b in present]


def filter_universe(
    sector: list[str] | None = None,
    industry: list[str] | None = None,
    mcap_bucket: list[str] | None = None,
    search: str | None = None,
) -> pd.DataFrame:
    df = load_universe()
    if sector:
        df = df[df["sector"].isin(sector)]
    if industry:
        df = df[df["industry"].isin(industry)]
    if mcap_bucket:
        df = df[df["mcap_bucket"].isin(mcap_bucket)]
    if search:
        s = search.strip().lower()
        df = df[df["name"].str.lower().str.contains(s) | df["symbol"].str.lower().str.contains(s)]
    return df.reset_index(drop=True)


def resolve_company(query: str) -> dict | None:
    """
    Resolve free-text company input ('TCS', 'Tata Consultancy', 'INFY.NS') to
    a row in the local universe using exact symbol match first, then fuzzy
    name matching. Returns None if nothing reasonably close is found --
    callers should fall back to a direct yfinance lookup in that case (lets
    users analyze companies outside the seed list too).
    """
    if not query:
        return None
    q = query.strip().upper()
    df = load_universe()

    # 1) exact symbol match (with or without .NS)
    candidates = {q, q if q.endswith(".NS") else f"{q}.NS"}
    exact = df[df["symbol"].isin(candidates)]
    if not exact.empty:
        return exact.iloc[0].to_dict()

    # 2) fuzzy match on company name
    choices = df["name"].tolist()
    match = process.extractOne(query, choices, scorer=fuzz.WRatio, score_cutoff=70)
    if match:
        name, score, idx = match
        return df.iloc[idx].to_dict()
    return None


def peers_in_industry(symbol: str, industry: str, n: int = 4) -> list[str]:
    df = load_universe()
    same = df[(df["industry"] == industry) & (df["symbol"] != symbol.upper())]
    return same["symbol"].head(n).tolist()
