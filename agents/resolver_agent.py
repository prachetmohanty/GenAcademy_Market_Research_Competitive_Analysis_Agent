"""
Resolver Agent
--------------
Job: turn whatever the user typed (a name, a partial name, or a ticker) into
a confirmed ticker + sector/industry, using the local universe first and
falling back to a direct yfinance lookup for companies outside the seed list.

This is the first node in the graph -- everything downstream depends on it,
so it's the one place we fail loudly (into `errors`) if resolution is
impossible, since there is nothing useful the rest of the pipeline can do
without a ticker.
"""
from __future__ import annotations

from agents.state import AgentState
from tools import market_data, universe


def resolve_company_node(state: AgentState) -> dict:
    query = state.get("company_input", "")
    errors = list(state.get("errors", []))
    warnings = list(state.get("warnings", []))

    row = universe.resolve_company(query)
    if row:
        return {
            "ticker": row["symbol"],
            "company_name": row["name"],
            "sector": row["sector"],
            "industry": row["industry"],
            "stage": "resolved_from_universe",
        }

    warnings.append(f"'{query}' not found in local universe -- trying a direct lookup.")
    fallback = market_data.resolve_ticker_via_yfinance(query)
    if fallback:
        return {
            "ticker": fallback["ticker"],
            "company_name": fallback.get("name") or fallback["ticker"],
            "sector": fallback.get("sector") or "Unknown",
            "industry": fallback.get("industry") or "Unknown",
            "warnings": warnings,
            "stage": "resolved_from_yfinance",
        }

    errors.append(
        f"Could not resolve '{query}' to a tradable ticker. Try a more exact "
        f"company name or an NSE ticker (e.g. 'TCS', 'TCS.NS')."
    )
    return {"ticker": "", "company_name": query, "errors": errors, "warnings": warnings, "stage": "resolution_failed"}
