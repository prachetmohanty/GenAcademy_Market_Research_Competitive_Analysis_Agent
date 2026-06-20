"""
Shared state passed between every node in the LangGraph pipeline.

Design notes (see README "Agent Framework" section for the full one-liner /
framework write-up required by the assignment):
  - Every external-call node writes into `errors` / `warnings` instead of
    raising, so one failing data source degrades that section gracefully
    instead of killing the whole run.
  - Nothing here is mutated outside its owning node -- each node returns a
    partial dict that LangGraph merges into the state.
  - There are no autonomous "write" actions anywhere in this graph (no
    sending, posting, deleting, trading). The only output is a report the
    user reviews on-screen and explicitly chooses to export.
"""
from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    # --- input ---
    company_input: str
    num_competitors: int

    # --- resolved identity ---
    ticker: str
    company_name: str
    sector: str
    industry: str

    # --- data ---
    fundamentals: dict[str, Any]
    competitors: list[str]
    competitor_fundamentals: list[dict[str, Any]]
    price_history: Any  # pandas DataFrame
    forecast: dict[str, Any]

    # --- news & sentiment ---
    news_articles: list[dict[str, Any]]
    sentiment: dict[str, Any]

    # --- LLM-generated analysis ---
    swot: dict[str, Any]
    pros_cons: dict[str, Any]
    forecast_commentary: str
    report_markdown: str
    executive_summary: str

    # --- run metadata ---
    errors: list[str]
    warnings: list[str]
    stage: str
