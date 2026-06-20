"""
OPTIONAL Zerodha Kite Connect extension -- disabled unless USE_ZERODHA=true.

Why this isn't the default data source
---------------------------------------
You shared the Zerodha MCP server config (mcp-remote -> https://mcp.kite.trade/mcp).
That MCP server is built for *LLM assistants* (Claude Desktop, Claude Code,
etc.) to call Kite as a tool over the Model Context Protocol -- it isn't
something a Streamlit Python backend imports and calls directly, since MCP
clients speak a stdio/SSE protocol meant for an agent host, not a plain
function call. If you want this app's own agents to use it as an MCP tool,
the supported path is to run this app's LangGraph agents through an MCP
client (e.g. `langchain-mcp-adapters`) configured with that same JSON -- happy
to wire that in as a follow-up if you want it.

For this app, the equivalent (and simpler) integration is Zerodha's official
`kiteconnect` Python SDK, used here for *live quotes only* (LTP, OHLC,
intraday) as a supplement to yfinance. Two things to know before enabling it:
  1. Kite Connect is a paid developer API (separate subscription from your
     trading account) -- https://developers.kite.trade
  2. Auth is a daily OAuth dance (login -> request_token -> access_token),
     not a static username/password. There is no way to "log in with your
     credentials" headlessly and safely -- you generate a fresh
     KITE_ACCESS_TOKEN each trading day and paste it into your .env.
     This app will never ask for or store your Zerodha password.

This module is intentionally not wired into the main LangGraph pipeline.
Import and call `get_ltp()` / `get_quote()` from a node if you enable it.
"""
from __future__ import annotations

import logging

from config import settings

logger = logging.getLogger(__name__)


def _get_kite_client():
    if not settings.use_zerodha:
        raise RuntimeError("Zerodha integration is disabled (set USE_ZERODHA=true in .env to enable).")
    if not (settings.kite_api_key and settings.kite_access_token):
        raise RuntimeError(
            "KITE_API_KEY and KITE_ACCESS_TOKEN must both be set in .env. "
            "Generate a fresh access token each trading day via the Kite Connect login flow: "
            "https://kite.trade/docs/connect/v3/user/#login-flow"
        )
    try:
        from kiteconnect import KiteConnect
    except ImportError as exc:
        raise RuntimeError("Run `pip install kiteconnect` to use the optional Zerodha extension.") from exc

    kite = KiteConnect(api_key=settings.kite_api_key)
    kite.set_access_token(settings.kite_access_token)
    return kite


def get_ltp(trading_symbols: list[str]) -> dict:
    """trading_symbols like ['NSE:TCS', 'NSE:INFY']. Returns {} on any failure."""
    try:
        kite = _get_kite_client()
        return kite.ltp(trading_symbols)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Zerodha get_ltp failed: %s", exc)
        return {}


def get_quote(trading_symbols: list[str]) -> dict:
    """Fuller quote (OHLC, volume, depth) than get_ltp. Returns {} on any failure."""
    try:
        kite = _get_kite_client()
        return kite.quote(trading_symbols)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Zerodha get_quote failed: %s", exc)
        return {}
