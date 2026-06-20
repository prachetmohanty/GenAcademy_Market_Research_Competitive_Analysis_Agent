# Market & Competitor Analysis Agent

A multi-agent research tool (Streamlit + LangGraph) that takes an NSE-listed
company name or ticker, pulls fundamentals and competitor data, scores recent
news sentiment, and generates a SWOT analysis, pros & cons, and a trend
forecast — packaged into a downloadable briefing.

Built for **Project 3A (Market Research Agent — Competitor Analysis), Track 2
(LangChain/LangGraph)** of the Mastering Agentic AI Bootcamp.

> This was built from the project brief and framework directly — not from the
> "Solution Kit" doc the handout asks you not to look at before submitting.

---

## 1. The one-liner

> My agent helps a PM, analyst, or founder research a company and its
> competitors in a web app, replacing the hours of manually pulling
> financials, googling news, and building a SWOT slide by hand. It resolves a
> company, pulls fundamentals + peer comparisons + recent news on its own
> using 7+ tools across 6 specialized agents, hands off to the user before
> any export happens, and I'll know it works when a user can get a usable
> competitive briefing for an NSE-listed company in under 2 minutes that
> they'd actually paste into a deck.

## 2. The Agent Framework

| Field | Answer |
|---|---|
| **Agent goal** | Take a company name/ticker and produce a structured competitive analysis briefing (fundamentals, peer comparison, SWOT, pros/cons, news sentiment, trend forecast). |
| **Where used** | Streamlit web app (local or self-hosted). |
| **Steps, in order** | 1) Resolve company → ticker/sector/industry. 2) Fetch fundamentals. 3) Discover same-industry competitors. 4) Fetch competitor fundamentals. 5) Fetch price history. 6) Compute statistical trend forecast. 7) Fetch recent news. 8) Score sentiment. 9) Generate SWOT (LLM). 10) Generate pros/cons (LLM). 11) Write forecast commentary (LLM). 12) Write executive summary (LLM). 13) Compile final report. |
| **Tools (read vs write)** | yfinance fundamentals **(read)**, yfinance price history **(read)**, Google News RSS **(read)**, local universe CSV lookup **(read)**, LLM calls (Groq or Nebius) for SWOT/pros-cons/sentiment-nuance/commentary/summary **(read/generate, no external side effects)**, PDF/Markdown file export **(write — gated behind an explicit user button click)**. Optional: Zerodha Kite Connect live quotes **(read, disabled by default)**. |
| **Memory** | Session-only (Streamlit `session_state` holds the last run's result so tab switches don't re-run the pipeline). No cross-session persistence and no use of past runs to influence future ones — each run is independent and stateless by design, since competitive research shouldn't be biased by a stale prior result. |
| **Never does** | Never trades, never sends/posts/emails anything, never auto-saves files to disk, never modifies any external system, never presents the forecast as investment advice. |
| **Human-in-the-loop** | Every section renders for review before any output leaves the app. The only "write" action (exporting the briefing as Markdown/PDF) requires an explicit button click — there is no autonomous send/save anywhere in the pipeline. |
| **On failure** | Every external-call node (data, news, LLM) catches its own exceptions, retries transient failures up to 3x, and on persistent failure records a warning/error into shared state and continues with partial data rather than aborting the run. The user sees exactly which sections degraded and why (e.g. "GROQ_API_KEY not set"). |
| **Success measure** | A user can pull up an NSE company they care about, see fundamentals + 2-4 peers + a SWOT + sentiment-scored news in under 2 minutes, with every section either populated or clearly marked as unavailable (never silently wrong). |

## 3. Architecture

Pattern: **sequential multi-agent pipeline** (LangGraph `StateGraph`), chosen
over a free-form ReAct agent because this is a fixed research workflow, not
an exploratory one — the steps and their order are always the same, so a
deterministic graph is more reliable and easier to debug than letting an LLM
decide control flow.

```
resolve_company
      │
      ▼
fetch_fundamentals → discover_competitors → fetch_competitor_data
      │
      ▼
fetch_price_history → compute_forecast
      │
      ▼
fetch_news → analyze_sentiment
      │
      ▼
generate_swot → generate_pros_cons → generate_forecast_commentary
      │
      ▼
generate_executive_summary → compile_report → END
```

**Six conceptual agents**, each its own module under `agents/`:

| Agent | File | Job |
|---|---|---|
| Resolver | `resolver_agent.py` | Free-text input → ticker + sector/industry |
| Data | `data_agent.py` | Fundamentals, competitor discovery, price history, forecast stats |
| News & Sentiment | `news_agent.py` | Google News RSS + LLM sentiment (VADER fallback) |
| Analysis | `analysis_agent.py` | SWOT + pros/cons (LLM, grounded in fetched data) |
| Forecast | `forecast_agent.py` | Narrates the statistical trend forecast (LLM) |
| Report | `report_agent.py` | Executive summary + final markdown synthesis |

The graph (`agents/graph.py`) is the orchestrator wiring them together.

**Why a local seed universe CSV instead of live NSE screening?**
NSE's screening endpoints need browser-like session cookies and routinely
block server-side scraping, and there's no free, reliable "list companies by
sector" API. `data/nse_universe_seed.csv` ships ~140 major NSE companies with
sector/industry/market-cap-bucket tags to power the dropdown slicers and
competitor discovery. Live numbers (price, ratios, news) always come from
yfinance at request time — the CSV only supplies static classification. Feel
free to extend it; it's just a CSV.

## 4. Setup

```bash
cd market_research_agent
python -m venv .venv && source .venv/bin/activate   # or your preferred env tool
pip install -r requirements.txt
cp .env.example .env
# edit .env: add GROQ_API_KEY at minimum (https://console.groq.com/keys)
# (or set LLM_PROVIDER=nebius and add NEBIUS_API_KEY instead -- see section 5)
streamlit run app.py
```

Without an LLM key set for the active provider, the app still runs —
fundamentals, peer
comparison, news, and the statistical forecast all work with zero LLM calls.
SWOT, pros/cons, sentiment nuance (falls back to VADER), forecast narrative,
and the executive summary will show a clear "LLM call failed" notice instead
of crashing.

## 5. Data sources (per your choices)

| Need | Source | Why |
|---|---|---|
| LLM (SWOT, sentiment, summaries, forecast narrative) | **Groq** by default (OpenAI-compatible, fast/cheap) — switch to **Nebius Token Factory** via `LLM_PROVIDER=nebius` in `.env` | You have Groq keys already. Nebius is kept as a one-line switch since the assignment requires at least one model call through it for cohort comparison — flip the env var before you submit if that requirement applies to your final grading run. |
| Fundamentals, ratios, price history | **yfinance** (free, no login) | You chose free public APIs over Screener.in login or paid Zerodha data. |
| News | **Google News RSS** (free, no key) | You chose free RSS over a paid NewsAPI key. An optional NewsAPI fallback path exists in `tools/news_fetch.py`, off by default. |

### About the Zerodha MCP you shared
The `mcp-remote` config you sent (`https://mcp.kite.trade/mcp`) is built for
**LLM assistant hosts** (Claude Desktop, Claude Code, etc.) to call Kite as a
tool over the Model Context Protocol — it's a different integration surface
than a Streamlit Python backend, which calls plain functions, not an MCP
stdio/SSE session. Two real paths if you want Zerodha data later:

1. **Simplest**: `tools/kite_optional.py` already wraps the official
   `kiteconnect` Python SDK for live quotes, disabled by default
   (`USE_ZERODHA=false`). Note Kite Connect is a *paid* developer API with a
   *daily* OAuth login flow (no static password) — this app will never ask
   for your Zerodha password.
2. **MCP-native**: if you specifically want this app's LangGraph agents
   calling Kite *as an MCP tool*, that's a `langchain-mcp-adapters` wiring
   job — happy to build that as a follow-up if you want the MCP angle for
   itself (e.g. to demo MCP tool-calling for the bootcamp).

## 6. Project structure

```
market_research_agent/
├── app.py                  # Streamlit entry point
├── config.py                # env-based settings, never hardcodes secrets
├── agents/                  # the 6 agents + LangGraph orchestrator + shared state
├── tools/                   # framework-agnostic data/LLM/news/sentiment/forecast functions
├── ui/                      # sidebar slicers, plotly charts, report export
├── utils/                   # display formatting helpers
└── data/nse_universe_seed.csv
```

## 7. Known limitations / honest caveats

- The seed universe (~140 companies) is a static classification list, not a
  live screener — market cap *numbers* shown are always live from yfinance,
  but which companies appear in the dropdowns is fixed until you edit the CSV.
- The forecast is a transparent log-linear trend + volatility band, not a
  predictive ML model — it's framed everywhere as a directional signal for
  research, not investment advice.
- yfinance's Indian-market coverage is occasionally inconsistent for smaller
  caps (some ratios come back `None`) — the UI shows "n/a" rather than
  guessing.
- This was built and tested in a sandboxed environment without direct access
  to Yahoo Finance / Google News at build time. Every module was unit-tested
  with synthetic data and the full Streamlit app was exercised end-to-end
  with `streamlit.testing.v1.AppTest` (including simulating LLM/network
  failures) to confirm nothing crashes — but please do a real run with your
  own `.env` before you consider it submission-ready, and tell me what you
  see if anything looks off once it's hitting live data.
