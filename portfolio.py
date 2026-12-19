"""Load aligned closing prices and calculate market-value weights."""
import numpy as np
import pandas as pd
import yfinance as yf
import re

def historical_window(period, lookback_dt=""):
    """Build Yahoo download arguments for the latest or a dated lookback."""
    date_text = lookback_dt.strip()

    if not date_text:
        return {"period": period}

    as_of = pd.to_datetime(date_text, format="%Y-%m-%d", errors="raise")

    # Support calendar periods such as "30d", "6mo", "1y", and "3y".
    match = re.fullmatch(r"([1-9]\d*)(d|mo|y)", period)
    if match is None:
        raise ValueError("For a dated lookback, use a period like '30d', '6mo', or '1y'.")

    amount = int(match.group(1))
    unit = {"d": "days", "mo": "months", "y": "years"}[match.group(2)]
    start = as_of - pd.DateOffset(**{unit: amount})

    # Yahoo's end date is exclusive. Add one day to include the as-of date.
    return {
        "start": start.date().isoformat(),
        "end": (as_of + pd.Timedelta(days=1)).date().isoformat(),
    }

def download_closes(tickers, period, *, adjusted, lookback_dt=""):
    window = historical_window(period, lookback_dt)
    data = yf.download(
        list(tickers), auto_adjust=adjusted, progress=False, **window
    )
    if data.empty or "Close" not in data:
        raise ValueError(f"No closing prices returned for {period}.")
    closes = data["Close"]
    if isinstance(closes, pd.Series):
        closes = closes.to_frame(name=list(tickers)[0])
    closes = closes.reindex(columns=list(tickers)).dropna(how="any")
    if closes.empty:
        raise ValueError(f"No shared closing date for all tickers during {period}.")
    if not np.isfinite(closes.to_numpy()).all() or (closes <= 0).any().any():
        raise ValueError("Closing prices must be positive and finite.")
    return closes


def calculate_current_weights(stock_list, *, lookback_dt=""):
    """Value each holding at the latest shared unadjusted close."""
    shares = pd.Series(stock_list, name="shares", dtype=float)
    if shares.empty or not np.isfinite(shares).all() or (shares <= 0).any():
        raise ValueError("Supply a positive finite share count for each ticker.")
    prices = download_closes(shares.index, "14d" if lookback_dt else "5d",
                             adjusted=False, lookback_dt=lookback_dt)
    portfolio = shares.to_frame()
    portfolio["price"] = prices.iloc[-1]
    portfolio["market_value"] = portfolio["shares"] * portfolio["price"]
    portfolio["weight"] = portfolio["market_value"] / portfolio["market_value"].sum()
    np.testing.assert_allclose(portfolio["weight"].sum(), 1.0)
    return portfolio
