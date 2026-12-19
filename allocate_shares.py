"""Size opening positions by percentage. Run this file directly in PyCharm.

The default run uses illustrative prices, not market quotes.
Run `python allocate_shares.py --latest` to fetch a common close from Yahoo.
All prices must use the same currency as total capital. Fees are excluded.
"""

from argparse import ArgumentParser
from decimal import Decimal
from pprint import pformat


# Illustrative inputs only (not live competition positions or market quotes).
TOTAL_CAPITAL = 100_000
TARGET_PCT = {"MSFT": 30, "JNJ": 30, "PG": 30}
LOT_SIZES = {"MSFT": 1, "JNJ": 1, "PG": 1}
SAVED_CLOSE = {"MSFT": "400.00", "JNJ": "160.00", "PG": "150.00"}


def allocate_shares(total_capital, target_pct, prices, lot_sizes=None):
    """Return ({ticker: positive share count}, unspent cash as a Decimal)."""
    capital = Decimal(str(total_capital))
    percentages = {ticker: Decimal(str(pct)) for ticker, pct in target_pct.items()}
    if not capital.is_finite() or capital <= 0:
        raise ValueError("Total capital must be positive and finite.")
    if any(not pct.is_finite() or pct < 0 for pct in percentages.values()):
        raise ValueError("Each target percentage must be finite and nonnegative.")
    if sum(percentages.values()) > 100:
        raise ValueError("Target percentages exceed 100%. Use 9 for 9%.")

    lot_sizes = lot_sizes or {}
    shares = {}
    cash = capital
    for ticker, pct in percentages.items():
        if pct == 0:
            continue
        if ticker not in prices:
            raise ValueError(f"Missing price for {ticker}. Supply a close or use --latest.")
        price = Decimal(str(prices[ticker]))
        lot = lot_sizes.get(ticker, 1)
        if not price.is_finite() or price <= 0:
            raise ValueError(f"Price for {ticker} must be positive and finite.")
        if type(lot) is not int or lot < 1:
            raise ValueError(f"Lot size for {ticker} must be a positive integer.")

        budget = capital * pct / 100
        lots = int(budget // (price * lot))
        if lots:
            shares[ticker] = lots * lot
            cash -= shares[ticker] * price

    return shares, cash


def latest_closes(tickers):
    """Use unadjusted closes from one shared trading date for all positions."""
    import yfinance as yf

    data = yf.download(tickers, period="5d", auto_adjust=False, progress=False)
    if data.empty or "Close" not in data:
        raise ValueError("Yahoo returned no prices. Check the tickers or use the saved closes.")
    closes = data["Close"]
    if closes.ndim == 1:
        closes = closes.to_frame(name=tickers[0])
    common_dates = closes.reindex(columns=tickers).dropna()
    if common_dates.empty:
        raise ValueError("No shared closing date for the requested tickers in the last five sessions.")
    row = common_dates.iloc[-1]
    # The sample SGX quotes use up to three decimals. Remove Yahoo float noise.
    prices = {ticker: f"{row[ticker]:.3f}" for ticker in tickers}
    return prices, str(row.name.date())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--latest", action="store_true", help="use recent Yahoo closes")
    args = parser.parse_args()
    tickers = [ticker for ticker, pct in TARGET_PCT.items() if pct != 0]
    prices, date = SAVED_CLOSE, "illustrative prices (not a market date)"
    if args.latest and tickers:
        prices, date = latest_closes(tickers)
    shares, cash = allocate_shares(TOTAL_CAPITAL, TARGET_PCT, prices, LOT_SIZES)

    print(f"Price source: {date}")
    print(f"stock_list = {pformat(shares, sort_dicts=False)}")
    invested = Decimal(str(TOTAL_CAPITAL)) - cash
    print(f"Invested value: {invested:,.2f}")
    print(f"Remaining cash: {cash:,.2f}")


if __name__ == "__main__":
    main()
