"""
Lightweight, dependency-free forecasting.

This intentionally does NOT use a heavyweight time-series library (Prophet,
ARIMA, etc.) -- for a competitor-research dashboard, a transparent log-linear
trend projection with a volatility-based confidence band is honest, fast, and
easy to explain to a non-technical user. It is explicitly framed everywhere
as a directional trend signal, not investment advice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def forecast_trend(price_history: pd.DataFrame, horizon_days: int = 30) -> dict:
    """
    Fits a linear trend to log(close price) over the available history and
    projects it forward `horizon_days`, with a +/-1 std-dev band derived from
    historical daily return volatility.

    Returns ok=False with a reason if there isn't enough history to fit a
    trend (e.g. brand-new listing, data gap).
    """
    if price_history is None or price_history.empty or "Close" not in price_history.columns:
        return {"ok": False, "error": "No price history available", "data": None}

    closes = price_history["Close"].dropna()
    if len(closes) < 20:
        return {"ok": False, "error": "Not enough price history to forecast (need 20+ data points)", "data": None}

    y = np.log(closes.values)
    x = np.arange(len(y))
    slope, intercept = np.polyfit(x, y, 1)

    daily_returns = closes.pct_change().dropna()
    daily_vol = float(daily_returns.std()) if not daily_returns.empty else 0.0

    last_idx = len(y) - 1
    last_price = float(closes.iloc[-1])
    future_idx = np.arange(last_idx + 1, last_idx + 1 + horizon_days)
    projected_log = intercept + slope * future_idx
    projected = np.exp(projected_log)

    # Volatility band widens with sqrt(time), standard random-walk assumption.
    band_pct = daily_vol * np.sqrt(np.arange(1, horizon_days + 1))
    upper = projected * (1 + band_pct)
    lower = projected * (1 - band_pct)

    future_dates = pd.bdate_range(start=closes.index[-1], periods=horizon_days + 1, freq="B")[1:]

    forecast_df = pd.DataFrame(
        {
            "date": future_dates,
            "forecast": projected,
            "lower_band": lower,
            "upper_band": upper,
        }
    )

    annualized_trend_pct = (np.exp(slope * 252) - 1) * 100
    horizon_change_pct = (projected[-1] / last_price - 1) * 100

    return {
        "ok": True,
        "error": None,
        "data": {
            "last_price": last_price,
            "horizon_days": horizon_days,
            "annualized_trend_pct": round(float(annualized_trend_pct), 2),
            "horizon_change_pct": round(float(horizon_change_pct), 2),
            "daily_volatility_pct": round(daily_vol * 100, 2),
            "forecast_table": forecast_df,
        },
    }
