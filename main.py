"""Public entry point for the modular portfolio simulator (v1.5)."""
import matplotlib.pyplot as plt
from simulation import simulate_paths, idle_cash
from portfolio import calculate_current_weights
from analysis import historical_statistics, report_simulation, validate_model
from efficient_frontier import portfolio_stats, minimum_variance_weights, build_frontier, plot_frontier, plot_cal

import numpy as np
import pandas as pd

# Example settings; edit for your own portfolio and valuation currency.
CASH_ANNUAL_RATE = 0.0
TRADING_DAYS = 38
RISK_FREE_RATE = 0.02  # Illustrative annual benchmark, not a live market quote.
HISTORICAL_LOOKBACK = "1y"
LOOKBACK_DT = ""  # YYYY-MM-DD to use a historical valuation and lookback.
MIN_ALLOCATION = 0.00
CAP_ALLOCATION = 0.20  # Set to 0.10 for a 10% equity-sleeve cap, if feasible.

# Illustrative US equity portfolio from V1 (all prices in USD).
stock_list = {
    "MSFT": 6, "JNJ": 12, "PG": 20, "NEE": 40, "XOM": 18,
    "JPM": 10, "CAT": 5, "LMT": 5, "O": 55, "MCD": 13,
}


def main():
    rf_horizon = RISK_FREE_RATE * TRADING_DAYS / 252
    cash_balance = float(input("Current uninvested cash (same currency as holdings): "))
    if not np.isfinite(cash_balance) or cash_balance < 0:
        raise ValueError("Cash balance must be finite and nonnegative.")

    portfolio = calculate_current_weights(stock_list, lookback_dt=LOOKBACK_DT)
    print("Current portfolio weights")
    print(portfolio["weight"].map("{:.2%}".format))

    mean_log_returns, log_cov_matrix = historical_statistics(
        portfolio, HISTORICAL_LOOKBACK, TRADING_DAYS, rf_horizon,
        lookback_dt=LOOKBACK_DT,
    )
    paths, terminal_returns = simulate_paths(
        portfolio, mean_log_returns, log_cov_matrix, TRADING_DAYS,
        iterations=10_000, seed=42,
    )
    tickers = log_cov_matrix.index
    scenarios = pd.DataFrame(terminal_returns, columns=tickers)
    expected_return, volatility = portfolio_stats(scenarios, portfolio["weight"])

    target_return = expected_return  # Match the current equity sleeve, if feasible.

    target_weights = None
    try:
        target_weights = minimum_variance_weights(
            scenarios, cap=CAP_ALLOCATION, min_weight=MIN_ALLOCATION,
            target_return=target_return,
        )
    except ValueError as exc:
        print(f"Target return unavailable under these constraints: {exc}")

    if target_weights is not None:
        achieved_return, target_vol = portfolio_stats(scenarios, target_weights)
        comparison = pd.DataFrame({
            "Current": portfolio["weight"], "Target": target_weights,
        })
        comparison["Change"] = comparison["Target"] - comparison["Current"]
        print(comparison.sort_values("Target", ascending=False).to_string(
            float_format="{:.2%}".format
        ))
        print(f"Requested return: {target_return:.2%}")
        print(f"Achieved return:  {achieved_return:.2%}")
        print(f"Target volatility: {target_vol:.2%} (current: {volatility:.2%})")

    path_returns = paths[:, -1] / paths[:, 0] - 1

    np.testing.assert_allclose(expected_return, path_returns.mean())
    np.testing.assert_allclose(volatility, path_returns.std(ddof=1))

    print(f"{TRADING_DAYS}-day expected return: {expected_return:.2%}")
    print(f"{TRADING_DAYS}-day volatility:      {volatility:.2%}")

    equal_weights = pd.Series(
        1 / len(scenarios.columns),
        index=scenarios.columns,
    )

    equal_return, equal_vol = portfolio_stats(scenarios, equal_weights)

    print(f"Equal-weight expected return: {equal_return:.2%}")
    print(f"Equal-weight volatility:      {equal_vol:.2%}")

    min_weights = minimum_variance_weights(scenarios, min_weight=MIN_ALLOCATION, cap=CAP_ALLOCATION)
    min_return, min_vol = portfolio_stats(scenarios, min_weights)

    print(f"Minimum-variance expected return: {min_return:.2%}")
    print(f"Minimum-variance volatility:      {min_vol:.2%}")
    print(min_weights.sort_values(ascending=False).map("{:.2%}".format))

    assert np.isclose(min_weights.sum(), 1.0)
    assert min_weights.between(MIN_ALLOCATION - 1e-8, CAP_ALLOCATION + 1e-8).all()
    assert min_vol <= equal_vol + 1e-8

    np.testing.assert_allclose(paths[:, 0], portfolio["market_value"].sum())
    np.testing.assert_allclose(
        scenarios @ portfolio.loc[tickers, "weight"],
        paths[:, -1] / paths[:, 0] - 1,
        rtol=1e-10, atol=1e-12,
    )

    account_paths = idle_cash(paths, cash_balance, CASH_ANNUAL_RATE)
    report_simulation(account_paths, TRADING_DAYS, rf_horizon)
    validate_model(portfolio, mean_log_returns, log_cov_matrix, paths, TRADING_DAYS)

    if CASH_ANNUAL_RATE == 0.0:
        np.testing.assert_allclose(account_paths - paths, cash_balance)

    frontier = build_frontier(
        scenarios,
        cap=CAP_ALLOCATION,
        min_weight=MIN_ALLOCATION,
    )

    ax = plot_frontier(
        frontier,
        TRADING_DAYS,
        current=(expected_return, volatility),
        equal_weight=(equal_return, equal_vol),
    )

    if target_weights is not None:
        ax.scatter(
            target_vol * 100, achieved_return * 100,
            marker="o", s=90, facecolors="none", edgecolors="red",
            label="Target-return portfolio", zorder=6,
        )

    account_returns = account_paths[:, -1] / account_paths[:, 0] - 1

    ax.scatter(
        account_returns.std(ddof=1) * 100,
        account_returns.mean() * 100,
        marker="P", s=110, color="black",
        label="Whole account (stocks + cash)",
        zorder=5,
    )

    tangency, max_sharpe = plot_cal(ax, frontier, rf_horizon)
    tangency_weights = minimum_variance_weights(
        scenarios,
        cap=CAP_ALLOCATION,
        min_weight=MIN_ALLOCATION,
        target_return=tangency["expected_return"],
    )

    comparison = pd.DataFrame({
        "Current equities": portfolio["weight"],
        "Tangency": tangency_weights,
    })
    comparison["Change"] = comparison["Tangency"] - comparison["Current equities"]

    print("\nStock weights at the highest-Sharpe point")
    print(comparison.sort_values("Tangency", ascending=False).to_string(
        formatters={
            "Current equities": "{:.2%}".format,
            "Tangency": "{:.2%}".format,
            "Change": "{:+.2%}".format,
        }
    ))

    account_weights = portfolio["market_value"].copy()
    account_weights.loc["Cash"] = cash_balance
    account_weights = account_weights / account_weights.sum()

    print("\nCurrent whole-account weights")
    print(account_weights.sort_values(ascending=False).map("{:.2%}".format))

    print(f"Tangency expected return: {tangency['expected_return']:.2%}")
    print(f"Tangency volatility:      {tangency['volatility']:.2%}")
    print(f"Tangency Sharpe ratio:    {max_sharpe:.3f}")


    plt.show()
    return scenarios


if __name__ == "__main__":
    main()
