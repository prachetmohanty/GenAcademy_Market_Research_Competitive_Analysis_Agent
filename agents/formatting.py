"""Small formatting helpers shared by the LLM-reasoning agents."""
from __future__ import annotations

from utils.formatting import fmt_inr_cr, fmt_pct


def _fmt(value, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:,.2f}{suffix}"
    return f"{value}{suffix}"


def format_fundamentals(f: dict) -> str:
    if not f or not f.get("ok"):
        return f"(fundamentals unavailable: {f.get('error') if f else 'no data'})"
    return (
        f"Name: {f.get('name')}\n"
        f"Sector / Industry: {f.get('sector')} / {f.get('industry')}\n"
        f"Market Cap: {fmt_inr_cr(f.get('market_cap'))}\n"
        f"Current Price: {_fmt(f.get('current_price'))}\n"
        f"P/E (trailing): {_fmt(f.get('pe_ratio'))} | Forward P/E: {_fmt(f.get('forward_pe'))}\n"
        f"Price/Book: {_fmt(f.get('price_to_book'))}\n"
        f"ROE: {fmt_pct(f.get('roe'))} | ROA: {fmt_pct(f.get('roa'))}\n"
        f"Net Margin: {fmt_pct(f.get('net_margin'))} | Operating Margin: {fmt_pct(f.get('operating_margin'))}\n"
        f"Revenue Growth (YoY): {fmt_pct(f.get('revenue_growth'))} | Earnings Growth: {fmt_pct(f.get('earnings_growth'))}\n"
        f"Debt/Equity: {_fmt(f.get('debt_to_equity'))}\n"
        f"Dividend Yield: {fmt_pct(f.get('dividend_yield'))}\n"
        f"Beta: {_fmt(f.get('beta'))}\n"
        f"52w Range: {_fmt(f.get('week52_low'))} - {_fmt(f.get('week52_high'))}\n"
        f"Employees: {_fmt(f.get('employees'))}\n"
        f"Business summary: {(f.get('business_summary') or '')[:600]}"
    )


def format_competitors(rows: list[dict]) -> str:
    if not rows:
        return "(no competitor data available)"
    lines = []
    for r in rows:
        if not r.get("ok"):
            lines.append(f"- {r.get('ticker')}: data unavailable")
            continue
        lines.append(
            f"- {r.get('name')} ({r.get('ticker')}): MCap {fmt_inr_cr(r.get('market_cap'))}, "
            f"P/E {_fmt(r.get('pe_ratio'))}, ROE {fmt_pct(r.get('roe'))}, "
            f"Net Margin {fmt_pct(r.get('net_margin'))}, Rev Growth {fmt_pct(r.get('revenue_growth'))}"
        )
    return "\n".join(lines)


def format_news(articles: list[dict], sentiment_items: list[dict] | None = None, limit: int = 10) -> str:
    if not articles:
        return "(no recent news found)"
    sent_by_headline = {i["headline"]: i for i in (sentiment_items or [])}
    lines = []
    for a in articles[:limit]:
        title = a.get("title", "")
        tag = sent_by_headline.get(title, {}).get("label")
        tag_str = f" [{tag}]" if tag else ""
        lines.append(f"- {title}{tag_str} ({a.get('source', 'unknown source')})")
    return "\n".join(lines)
