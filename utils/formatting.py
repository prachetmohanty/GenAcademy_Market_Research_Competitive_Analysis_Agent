"""Display-only formatting helpers (Indian numbering, percentages, currency)."""
from __future__ import annotations


def fmt_inr_cr(value) -> str:
    """Format a raw rupee value as crores, e.g. 1234567890 -> '₹123.5 Cr'."""
    if value is None:
        return "n/a"
    try:
        cr = float(value) / 1e7
    except (TypeError, ValueError):
        return "n/a"
    if abs(cr) >= 1e5:
        return f"₹{cr/1e5:,.2f} Lakh Cr"
    return f"₹{cr:,.1f} Cr"


def fmt_pct(value, already_fraction: bool = True) -> str:
    if value is None:
        return "n/a"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if already_fraction:
        v *= 100
    return f"{v:,.2f}%"


def fmt_num(value, decimals: int = 2) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):,.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def sentiment_emoji(label: str) -> str:
    return {"positive": "🟢", "negative": "🔴", "neutral": "🟡"}.get(label, "⚪")
