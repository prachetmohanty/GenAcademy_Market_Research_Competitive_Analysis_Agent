"""
Sidebar: the dropdown slicers (Market Cap, Sector, Industry) that narrow down
the company universe, plus the company picker and run button.

Filtering flow: Sector -> Industry options narrow to match -> the company
dropdown narrows to match both, so each slicer progressively constrains the
next. A free-text box is also available for companies outside the seed
universe (resolved via direct yfinance lookup downstream).
"""
from __future__ import annotations

import streamlit as st

from config import active_llm_key_env_var, llm_is_configured, settings
from tools import universe


def render_sidebar() -> dict:
    st.sidebar.header("🔎 Narrow your search")

    all_sectors = universe.sectors()
    sel_sectors = st.sidebar.multiselect("Sector", all_sectors)

    industry_options = universe.industries(sel_sectors[0] if len(sel_sectors) == 1 else None)
    if len(sel_sectors) > 1:
        # union of industries across the selected sectors
        df = universe.load_universe()
        industry_options = sorted(df[df["sector"].isin(sel_sectors)]["industry"].unique().tolist())
    sel_industries = st.sidebar.multiselect("Industry", industry_options)

    sel_mcap = st.sidebar.multiselect("Market Cap bucket", universe.mcap_buckets())

    filtered = universe.filter_universe(sector=sel_sectors or None, industry=sel_industries or None, mcap_bucket=sel_mcap or None)

    st.sidebar.caption(f"{len(filtered)} companies match your filters")

    options = ["— type a company name/ticker instead —"] + (
        filtered["name"] + " (" + filtered["symbol"] + ")"
    ).tolist()
    picked = st.sidebar.selectbox("Pick a company from filtered list", options)

    free_text = ""
    if picked == options[0]:
        free_text = st.sidebar.text_input(
            "Or type any company name / NSE ticker", placeholder="e.g. Tata Consultancy Services or TCS"
        )
        company_query = free_text
    else:
        company_query = picked.split(" (")[-1].rstrip(")")

    num_competitors = st.sidebar.slider("Number of competitors to compare", min_value=2, max_value=6, value=4)

    st.sidebar.divider()
    if not llm_is_configured():
        st.sidebar.warning(
            f"⚠️ {active_llm_key_env_var()} not set (provider: {settings.llm_provider}). "
            "SWOT, pros/cons, sentiment nuance, and report writing need it. "
            "Copy .env.example to .env and add your key."
        )

    run_clicked = st.sidebar.button("🚀 Run Analysis", type="primary", width="stretch", disabled=not company_query)

    st.sidebar.divider()
    st.sidebar.caption(
        f"Data: Yahoo Finance (fundamentals & price history) · Google News RSS (headlines) · "
        f"{settings.llm_provider.title()} (SWOT/sentiment/report LLM calls). Research tooling, not financial advice."
    )

    return {
        "company_query": company_query,
        "num_competitors": num_competitors,
        "run_clicked": run_clicked,
    }
