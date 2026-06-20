"""
Market & Competitor Analysis Agent -- Streamlit entry point.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from agents.graph import run_pipeline
from config import active_llm_key_env_var
from ui.charts import comparison_bar_chart, price_and_forecast_chart
from ui.report_export import markdown_to_pdf_bytes
from ui.sidebar import render_sidebar
from utils.formatting import fmt_inr_cr, fmt_num, fmt_pct, sentiment_emoji

st.set_page_config(page_title="Market & Competitor Analysis Agent", page_icon="📊", layout="wide")

STAGE_LABELS = {
    "resolve_company": "Resolving company...",
    "fetch_fundamentals": "Fetching fundamentals...",
    "discover_competitors": "Discovering competitors...",
    "fetch_competitor_data": "Fetching competitor data...",
    "fetch_price_history": "Fetching price history...",
    "compute_forecast": "Computing trend forecast...",
    "fetch_news": "Fetching recent news...",
    "analyze_sentiment": "Scoring news sentiment...",
    "generate_swot": "Generating SWOT analysis...",
    "generate_pros_cons": "Generating pros & cons...",
    "generate_forecast_commentary": "Writing forecast commentary...",
    "generate_executive_summary": "Writing executive summary...",
    "compile_report": "Compiling final report...",
}

st.title("📊 Market & Competitor Analysis Agent")
st.caption(
    "Multi-agent research pipeline: resolves a company, pulls fundamentals & peers, "
    "scores recent news sentiment, and generates SWOT, pros/cons, and a trend forecast."
)

sidebar = render_sidebar()

if "result" not in st.session_state:
    st.session_state.result = None

if sidebar["run_clicked"] and sidebar["company_query"]:
    state: dict = {}
    with st.status("Running multi-agent analysis...", expanded=True) as status:
        for node_name, partial in run_pipeline(sidebar["company_query"], sidebar["num_competitors"]):
            state.update(partial)
            label = STAGE_LABELS.get(node_name, node_name)
            st.write(f"✅ {label}")
        if state.get("ticker"):
            status.update(label=f"Done -- {state.get('company_name')} ({state.get('ticker')})", state="complete")
        else:
            status.update(label="Could not resolve that company.", state="error")
    st.session_state.result = state

result = st.session_state.result

if not result:
    st.info("👈 Pick a company (or filter by sector/industry/market cap) in the sidebar, then click **Run Analysis**.")
    st.stop()

if not result.get("ticker"):
    st.error("\n".join(result.get("errors", ["Could not resolve that company."])))
    st.stop()

for w in result.get("warnings", []):
    st.warning(w, icon="⚠️")

tabs = st.tabs(["Overview", "Peer Comparison", "SWOT", "Pros & Cons", "News & Sentiment", "Forecast", "Full Report"])

# ---------------- Overview ----------------
with tabs[0]:
    f = result.get("fundamentals", {})
    st.subheader(f"{result.get('company_name')} ({result.get('ticker')})")
    st.caption(f"{result.get('sector')} → {result.get('industry')}")

    if result.get("executive_summary"):
        st.markdown(f"> {result['executive_summary']}")

    if f.get("ok"):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Market Cap", fmt_inr_cr(f.get("market_cap")))
        c2.metric("Price", fmt_num(f.get("current_price")))
        c3.metric("P/E (trailing)", fmt_num(f.get("pe_ratio")))
        c4.metric("ROE", fmt_pct(f.get("roe")))

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Net Margin", fmt_pct(f.get("net_margin")))
        c6.metric("Revenue Growth (YoY)", fmt_pct(f.get("revenue_growth")))
        c7.metric("Debt/Equity", fmt_num(f.get("debt_to_equity")))
        c8.metric("Dividend Yield", fmt_pct(f.get("dividend_yield")))

        if f.get("business_summary"):
            with st.expander("Business summary"):
                st.write(f["business_summary"])
    else:
        st.error(f"Fundamentals unavailable: {f.get('error')}")

# ---------------- Peer Comparison ----------------
with tabs[1]:
    competitor_rows = result.get("competitor_fundamentals", [])
    self_row = result.get("fundamentals", {})
    all_rows = ([self_row] if self_row.get("ok") else []) + competitor_rows

    if len(all_rows) <= 1:
        st.info("No competitor data available for comparison (try a company already in the seed universe, e.g. TCS, INFY, HDFCBANK).")
    else:
        col1, col2 = st.columns(2)
        col1.plotly_chart(comparison_bar_chart(all_rows, "market_cap", "Market Cap (raw)"), width="stretch")
        col2.plotly_chart(comparison_bar_chart(all_rows, "pe_ratio", "P/E Ratio (trailing)"), width="stretch")

        col3, col4 = st.columns(2)
        col3.plotly_chart(comparison_bar_chart(all_rows, "roe", "Return on Equity", pct=True), width="stretch")
        col4.plotly_chart(comparison_bar_chart(all_rows, "net_margin", "Net Margin", pct=True), width="stretch")

        st.dataframe(
            [
                {
                    "Company": r.get("name") or r.get("ticker"),
                    "Ticker": r.get("ticker"),
                    "Market Cap": fmt_inr_cr(r.get("market_cap")),
                    "P/E": fmt_num(r.get("pe_ratio")),
                    "ROE": fmt_pct(r.get("roe")),
                    "Net Margin": fmt_pct(r.get("net_margin")),
                    "Rev Growth": fmt_pct(r.get("revenue_growth")),
                    "Debt/Equity": fmt_num(r.get("debt_to_equity")),
                }
                for r in all_rows
                if r.get("ok")
            ],
            width="stretch",
            hide_index=True,
        )

# ---------------- SWOT ----------------
with tabs[2]:
    swot = result.get("swot", {})
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 💪 Strengths")
        for s in swot.get("strengths", []):
            st.markdown(f"- {s}")
        st.markdown("#### 🌱 Opportunities")
        for s in swot.get("opportunities", []):
            st.markdown(f"- {s}")
    with c2:
        st.markdown("#### ⚠️ Weaknesses")
        for s in swot.get("weaknesses", []):
            st.markdown(f"- {s}")
        st.markdown("#### 🔥 Threats")
        for s in swot.get("threats", []):
            st.markdown(f"- {s}")
    if not any(swot.values()):
        st.info(f"SWOT not generated -- check that {active_llm_key_env_var()} is set in your .env file.")

# ---------------- Pros & Cons ----------------
with tabs[3]:
    pc = result.get("pros_cons", {})
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### ✅ Pros")
        for p in pc.get("pros", []):
            st.markdown(f"- {p}")
    with c2:
        st.markdown("#### ❌ Cons")
        for p in pc.get("cons", []):
            st.markdown(f"- {p}")
    if not pc.get("pros") and not pc.get("cons"):
        st.info(f"Pros/cons not generated -- check that {active_llm_key_env_var()} is set in your .env file.")

# ---------------- News & Sentiment ----------------
with tabs[4]:
    sentiment = result.get("sentiment", {})
    if sentiment:
        c1, c2, c3 = st.columns(3)
        c1.metric("Overall Sentiment", f"{sentiment_emoji(sentiment.get('overall_label', 'neutral'))} {sentiment.get('overall_label', 'neutral').title()}")
        c2.metric("Score", fmt_num(sentiment.get("overall_score"), 2))
        counts = sentiment.get("counts", {})
        c3.metric("Headlines scored", len(sentiment.get("items", [])))
        st.caption(f"Positive: {counts.get('positive', 0)} · Neutral: {counts.get('neutral', 0)} · Negative: {counts.get('negative', 0)} · method: {sentiment.get('method')}")

    articles = result.get("news_articles", [])
    sent_by_headline = {i["headline"]: i for i in sentiment.get("items", [])}
    if not articles:
        st.info("No recent news found.")
    for a in articles:
        item = sent_by_headline.get(a.get("title", ""))
        emoji = sentiment_emoji(item["label"]) if item else "⚪"
        st.markdown(f"{emoji} **[{a.get('title')}]({a.get('link')})**")
        st.caption(f"{a.get('source', 'Unknown source')} · {a.get('published', '')}" + (f" · {item['reason']}" if item and item.get("reason") else ""))

# ---------------- Forecast ----------------
with tabs[5]:
    forecast = result.get("forecast", {})
    if forecast.get("ok"):
        data = forecast["data"]
        c1, c2, c3 = st.columns(3)
        c1.metric("30-day trend-implied change", fmt_num(data["horizon_change_pct"]) + "%")
        c2.metric("Annualized trend", fmt_num(data["annualized_trend_pct"]) + "%")
        c3.metric("Daily volatility", fmt_num(data["daily_volatility_pct"]) + "%")
        st.plotly_chart(
            price_and_forecast_chart(result.get("price_history"), data["forecast_table"], result.get("ticker", "")),
            width="stretch",
        )
        st.markdown(result.get("forecast_commentary", ""))
        st.caption("⚠️ Statistical trend projection for research context only. Not investment advice.")
    else:
        st.info(f"Forecast unavailable: {forecast.get('error', 'no data')}")

# ---------------- Full Report ----------------
with tabs[6]:
    report_md = result.get("report_markdown", "")
    st.markdown(report_md)
    st.divider()
    c1, c2 = st.columns(2)
    c1.download_button(
        "⬇️ Download as Markdown",
        data=report_md,
        file_name=f"{result.get('ticker', 'report')}_briefing.md",
        mime="text/markdown",
        width="stretch",
    )
    try:
        pdf_bytes = markdown_to_pdf_bytes(report_md, title=f"{result.get('company_name')} Briefing")
        c2.download_button(
            "⬇️ Download as PDF",
            data=pdf_bytes,
            file_name=f"{result.get('ticker', 'report')}_briefing.pdf",
            mime="application/pdf",
            width="stretch",
        )
    except Exception as exc:  # noqa: BLE001
        c2.error(f"PDF export failed: {exc}")
