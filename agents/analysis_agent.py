"""
Analysis Agent
--------------
Job: turn the raw fundamentals/competitor/news data into a SWOT analysis and
a pros/cons list, via the configured LLM provider (Groq or Nebius -- see
config.py). Grounded explicitly in the data pulled
upstream (not just the model's background knowledge) and asked to flag where
it's inferring vs citing a concrete figure, to keep this defensible as
"analysis" rather than fabricated-sounding claims.
"""
from __future__ import annotations

from agents.formatting import format_competitors, format_fundamentals, format_news
from agents.state import AgentState
from config import active_llm_key_env_var
from tools.llm_client import chat_json

SWOT_PROMPT = """You are an equity research analyst producing a SWOT analysis for {company}
({ticker}), operating in the {sector} sector / {industry} industry.

Ground your analysis in the data below. Where you go beyond the given data
(general industry knowledge), keep it clearly inferential and don't invent
specific numbers that aren't in the data.

=== FUNDAMENTALS ===
{fundamentals}

=== COMPETITORS (same industry) ===
{competitors}

=== RECENT NEWS HEADLINES ===
{news}

Return JSON exactly in this shape:
{{
  "strengths": ["...", "...", "..."],
  "weaknesses": ["...", "...", "..."],
  "opportunities": ["...", "...", "..."],
  "threats": ["...", "...", "..."]
}}
3 to 5 concise bullet points per category, each one sentence, specific to this company (not generic boilerplate)."""

PROS_CONS_PROMPT = """You are an investment analyst. Based on the same data used for the SWOT
below, write a crisp pros/cons list for {company} ({ticker}) from the
perspective of someone deciding whether to research it further as an
investment or competitive benchmark. This is analysis, not financial advice.

=== FUNDAMENTALS ===
{fundamentals}

=== COMPETITORS ===
{competitors}

=== SWOT (already generated) ===
{swot}

Return JSON exactly in this shape:
{{
  "pros": ["...", "...", "..."],
  "cons": ["...", "...", "..."]
}}
3 to 5 bullets each, one sentence, no duplication of the exact same point across pros/cons."""


def generate_swot_node(state: AgentState) -> dict:
    errors = list(state.get("errors", []))
    fundamentals_str = format_fundamentals(state.get("fundamentals", {}))
    competitors_str = format_competitors(state.get("competitor_fundamentals", []))
    news_str = format_news(state.get("news_articles", []), state.get("sentiment", {}).get("items"))

    prompt = SWOT_PROMPT.format(
        company=state.get("company_name", "the company"),
        ticker=state.get("ticker", ""),
        sector=state.get("sector", "Unknown"),
        industry=state.get("industry", "Unknown"),
        fundamentals=fundamentals_str,
        competitors=competitors_str,
        news=news_str,
    )
    swot = chat_json(prompt, system="You are a careful, data-grounded equity research analyst.")
    if not swot or not all(k in swot for k in ("strengths", "weaknesses", "opportunities", "threats")):
        errors.append(f"SWOT generation failed or returned an unexpected format (check {active_llm_key_env_var()} / API status).")
        swot = swot or {"strengths": [], "weaknesses": [], "opportunities": [], "threats": []}
    return {"swot": swot, "errors": errors}


def generate_pros_cons_node(state: AgentState) -> dict:
    errors = list(state.get("errors", []))
    fundamentals_str = format_fundamentals(state.get("fundamentals", {}))
    competitors_str = format_competitors(state.get("competitor_fundamentals", []))
    swot = state.get("swot", {})

    prompt = PROS_CONS_PROMPT.format(
        company=state.get("company_name", "the company"),
        ticker=state.get("ticker", ""),
        fundamentals=fundamentals_str,
        competitors=competitors_str,
        swot=swot,
    )
    pros_cons = chat_json(prompt, system="You are a careful, data-grounded equity research analyst.")
    if not pros_cons or not all(k in pros_cons for k in ("pros", "cons")):
        errors.append(f"Pros/Cons generation failed or returned an unexpected format (check {active_llm_key_env_var()} / API status).")
        pros_cons = pros_cons or {"pros": [], "cons": []}
    return {"pros_cons": pros_cons, "errors": errors}
