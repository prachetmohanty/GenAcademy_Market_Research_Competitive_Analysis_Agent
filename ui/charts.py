"""Plotly chart builders used by app.py's tabs."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


def comparison_bar_chart(rows: list[dict], metric: str, title: str, pct: bool = False) -> go.Figure:
    """rows: list of fundamentals dicts (must include 'name' and the metric key)."""
    names, values = [], []
    for r in rows:
        if not r.get("ok"):
            continue
        v = r.get(metric)
        if v is None:
            continue
        names.append(r.get("name") or r.get("ticker"))
        values.append(v * 100 if pct else v)

    fig = go.Figure(go.Bar(x=names, y=values, marker_color="#3B82F6"))
    fig.update_layout(title=title, margin=dict(t=40, b=20, l=20, r=20), height=320)
    return fig


def price_and_forecast_chart(price_history: pd.DataFrame, forecast_table: pd.DataFrame | None, ticker: str) -> go.Figure:
    fig = go.Figure()
    if price_history is not None and not price_history.empty:
        fig.add_trace(
            go.Scatter(x=price_history.index, y=price_history["Close"], mode="lines", name="Historical Close", line=dict(color="#3B82F6"))
        )
    if forecast_table is not None and not forecast_table.empty:
        fig.add_trace(
            go.Scatter(x=forecast_table["date"], y=forecast_table["forecast"], mode="lines", name="Trend Forecast", line=dict(color="#F97316", dash="dash"))
        )
        fig.add_trace(
            go.Scatter(
                x=pd.concat([forecast_table["date"], forecast_table["date"][::-1]]),
                y=pd.concat([forecast_table["upper_band"], forecast_table["lower_band"][::-1]]),
                fill="toself",
                fillcolor="rgba(249,115,22,0.15)",
                line=dict(color="rgba(255,255,255,0)"),
                name="Volatility Band",
                showlegend=True,
            )
        )
    fig.update_layout(title=f"{ticker} -- Price History & 30-Day Trend Forecast", margin=dict(t=40, b=20, l=20, r=20), height=420)
    return fig
