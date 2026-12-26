"""Public entry point for the modular portfolio simulator (v1.5)."""
import matplotlib.pyplot as plt
from simulation import simulate_paths, idle_cash
from portfolio import calculate_current_weights
from analysis import (calculate_risk_metrics, historical_statistics, plot_simulation,
                      report_simulation, validate_model)
from efficient_frontier import optimize_portfolio, plot_optimization, report_optimization
from distributions import NormalDistribution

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

# Distribution parameters
shock_model = {"Normal": NormalDistribution()}
ITERATIONS = 10_000
SEED = 42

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


    account_weights = portfolio["market_value"].copy()
    account_weights.loc["Cash"] = cash_balance
    account_weights = account_weights / account_weights.sum()

    print("\nCurrent whole-account weights")
    print(account_weights.sort_values(ascending=False).map("{:.2%}".format))

    tickers = log_cov_matrix.index
    results = {}

    for name, distribution in shock_model.items():
        print(f"Running simulation: {name}")

        paths, terminal_returns = simulate_paths(
            portfolio,
            mean_log_returns,
            log_cov_matrix,
            TRADING_DAYS,
            distribution=distribution,
            iterations=ITERATIONS,
            seed=SEED
        )

        account_paths = idle_cash(paths, cash_balance, CASH_ANNUAL_RATE)
        metrics = calculate_risk_metrics(account_paths, rf_horizon)
        report_simulation(metrics, TRADING_DAYS, name)
        plot_simulation(account_paths, name)

        scenarios = pd.DataFrame(terminal_returns, columns=tickers)
        optimization = optimize_portfolio(
            scenarios, portfolio["weight"], rf_horizon,
            cap=CAP_ALLOCATION, min_weight=MIN_ALLOCATION,
        )
        report_optimization(optimization, name)
        plot_optimization(optimization, TRADING_DAYS, rf_horizon, name, account_metrics=metrics)

        # Reconcile the simulated equities separately from the account including cash.
        path_returns = paths[:, -1] / paths[:, 0] - 1
        np.testing.assert_allclose(paths[:, 0], portfolio["market_value"].sum())
        np.testing.assert_allclose(scenarios @ portfolio.loc[tickers, "weight"],
                                   path_returns, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(optimization["current"]["expected_return"], path_returns.mean())
        np.testing.assert_allclose(optimization["current"]["volatility"], path_returns.std(ddof=1))
        if CASH_ANNUAL_RATE == 0.0:
            np.testing.assert_allclose(account_paths - paths, cash_balance)

        # The current analytical terminal-value check assumes Gaussian shocks.
        if type(distribution) is NormalDistribution:
            validate_model(portfolio, mean_log_returns, log_cov_matrix, paths, TRADING_DAYS)

        results[name] = {
            "risk_metrics": metrics,
            "optimization": optimization,
            "paths": paths,
            "terminal_returns": terminal_returns,
        }

    plt.show()
    return results


if __name__ == "__main__":
    main()
