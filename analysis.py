"""Historical statistics, Monte Carlo risk reporting and model validation."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from diagnostics import distribution_diagnostics
from portfolio import download_closes


def historical_statistics(portfolio, lookback, trading_days, rf_horizon, *, lookback_dt=""):
    historical_prices = download_closes(
        portfolio.index, lookback, adjusted=True, lookback_dt=lookback_dt
    )
    if len(historical_prices) < 3:
        raise ValueError("At least three common closing prices are required.")
    historical_returns = historical_prices.pct_change().dropna()
    log_returns = np.log1p(historical_returns) #numpy formula that auto adds 1 to simple returns (bc simple returns = [Pn/P(n-1)] -1)

    # Data integrity checks - ensure sufficient data
    assert np.isfinite(log_returns.to_numpy()).all(), "Invalid historical log returns detected"

    #historical data coverage
    print("\n=============== HISTORICAL DATA =================")
    print(f"Sample Start: {historical_prices.index.min().date()}")
    print(f"Sample End: {historical_prices.index.max().date()}")
    print(f"Trading Observations: {len(log_returns)}")

    mean_returns = historical_returns.mean(axis=0) #default is axis = 0 which calculates mean of columns


    mean_log_returns = log_returns.mean()

    # Scale daily historical estimates to the simulation horizon.
    horizon_returns = mean_returns * trading_days


    cov_matrix = historical_returns.cov() * trading_days



    weights = portfolio.loc[cov_matrix.index, "weight"].to_numpy() #ensures that each weight is correctly located in the matrix
    assert np.isclose(weights.sum(), 1.0), "Portfolio weights do not sum to 1"
    assert np.isfinite(weights).all(), "Invalid portfolio weights detected"

    portfolio_vol = np.sqrt(weights @ cov_matrix.to_numpy() @ weights)
    sharpe_pf = ((horizon_returns*portfolio.loc[horizon_returns.index,"weight"]).sum() - rf_horizon) / portfolio_vol


    #MRC and CRC
    cov_weighted = cov_matrix.to_numpy() @ weights #weighted sum of covariance of stocks (wi*cov(i,j))
    mrc = cov_weighted / portfolio_vol #marginal contribution to portfolio vol
    crc = weights * mrc #component contribution to vol
    risk_pct = crc / portfolio_vol #percentage component contribution to entire portfolio risk

    #Check that CRC sums to portfolio vol
    assert np.isclose(crc.sum(), portfolio_vol), "Risk contributions do not sum to portfolio volatility"

    risk_stats = pd.DataFrame({
        "Weight (%)": weights * 100,
        "Average Return (%)" : horizon_returns * 100,
        "MRC": mrc,
        "CRC": crc,
        "Risk Contribution (%)": risk_pct * 100,

    }, index=cov_matrix.index)

    print(f"=============== HISTORICAL PORTFOLIO STATS =================")
    print(risk_stats.round({
        "Weight (%)": 2,
        "Average Return (%)": 2,
        "MRC": 4,
        "CRC": 4,
        "Risk Contribution (%)": 2,

    }))
    print(f"Sharpe Ratio: {sharpe_pf:.2f}, assuming risk free rate of {rf_horizon:.2%}\n"
          f"Portfolio Volatility: {portfolio_vol:.2%}")

    diagnostics = distribution_diagnostics(log_returns)

    print("\n=============== DISTRIBUTIONAL DIAGNOSTICS =================")
    print(diagnostics.round(4).to_string())

    return mean_log_returns, log_returns.cov()


def report_simulation(paths, trading_days, rf_horizon):
    iterations = len(paths)
    assert np.isfinite(paths).all() and (paths > 0).all()
    mean_path = paths.mean(axis=0)
    plt.figure(figsize=(12, 6))

    # Plot all simulated paths
    plt.plot(paths[::10].T, color="grey", alpha=0.1, linewidth=0.5)  # Draw 1 in 10 paths for speed

    # Plot mean portfolio value
    plt.plot(mean_path, color="red", linewidth=2.5, label="Mean Portfolio Value")

    # Initial portfolio value
    plt.axhline(paths[0, 0], color="black", linestyle="--",
                label="Initial Portfolio Value")

    plt.title(f"Monte Carlo Portfolio Simulation ({iterations} Iterations)")
    plt.xlabel("Trading Days")
    plt.ylabel("Portfolio Value ($)")
    plt.legend(loc="upper left")
    plt.grid(alpha=0.2)
    # plt.show()

    path_returns = paths[:,-1]/paths[:,0] -1 #calculate simulated % returns
    path_mean = path_returns.mean()
    path_std = path_returns.std(ddof=1)
    path_median = np.median(path_returns)

    plt.figure()
    plt.hist(path_returns, bins=30)
    plt.xlabel("Holding-period return")
    plt.ylabel("Simulations")
    # plt.show()

    #========== Risk Metrics and MC simulation analysis ===================
    prob_loss = (path_returns < 0).mean()
    print("\n=============== SIMULATION RESULTS =================")
    print(f"{trading_days}-day Expected Return: {path_mean:.2%}")
    print(f"Simulation Median: {path_median:.2%}")
    print(f"{trading_days}-day Terminal Return Std: {path_std:.2%}")
    print(f"Probability of Loss: {prob_loss:.2%}")

    return_threshold_5 = np.percentile(path_returns, 5) #calculate the value at risk at 95% confidence level
    var_95 = max(0, -return_threshold_5) #returns 0 if loss threshold is non positive
    print(f"95% Value at Risk: {var_95:.2%}")

    # Expected shortfall: average of the worst 5% of terminal returns.
    # Use the unfloored return quantile, not the zero-floored VaR.
    tail_returns = path_returns[path_returns <= return_threshold_5]
    es_95 = -tail_returns.mean()  # Positive when the average tail return is a loss
    print(f"95% Expected Shortfall: {es_95:.2%}")

    #Expected Max Drawdown
    running_peaks = np.maximum.accumulate(paths, axis=1) #axis=1 means check horizontally across the array (5000 rows,253 cols)
    drawdowns = paths/running_peaks - 1
    paths_mdd = np.min(drawdowns, axis=1)
    mean_mdd = paths_mdd.mean()
    median_mdd = np.median(paths_mdd)
    prob_mdd_20 = (paths_mdd <= -0.20).mean()
    prob_terminal_loss_20 = (path_returns <= -0.20).mean() #comparing MDD to total prob that returns <-20%

    #Checks if MDD is between -100% and 0%
    assert ((paths_mdd >= -1) & (paths_mdd <= 0)).all(), "Invalid maximum drawdown"

    print(f"Mean Maximum Drawdown: {mean_mdd:.2%}")
    print(f"Median Maximum Drawdown: {median_mdd:.2%}")
    print(f"Probability of 20% Drawdown: {prob_mdd_20:.2%}")
    print(f"Probability of 20% Terminal Loss: {prob_terminal_loss_20:.2%}")

    sim_sharpe = (path_returns.mean() - rf_horizon) / path_returns.std(ddof=1)
    print(f"{trading_days}-day Sharpe Ratio: {sim_sharpe:.2f}")


def validate_model(portfolio, mean_log_returns, log_cov_matrix, paths, trading_days):
    tickers = log_cov_matrix.index
    n_stocks = len(tickers)
    L = np.linalg.cholesky(log_cov_matrix)
    mu = mean_log_returns.loc[tickers].to_numpy().reshape(-1, 1)
    mean_path = paths.mean(axis=0)
    validation_rng = np.random.default_rng(123)

    n_samples = 100000

    Z_test = validation_rng.standard_normal(
        size=(n_stocks, n_samples)
    )

    epsilon_test = L @ Z_test
    sim_cov_matrix = np.cov(epsilon_test)
    sim_cov_df = pd.DataFrame(
        sim_cov_matrix,
        index=log_cov_matrix.index,
        columns=log_cov_matrix.columns
    )

    #better measure of overall discrepancy using Frobenius norm
    cov_error = sim_cov_df - log_cov_matrix
    cov_relative_error = (
        np.linalg.norm(cov_error.to_numpy(), ord="fro")
        / np.linalg.norm(log_cov_matrix.to_numpy(), ord="fro")
    )

    print(f"Relative Covariance Error: {cov_relative_error:.2%}")


    #Check simulation mean
    sim_log_returns_test = mu + epsilon_test
    sim_mean_log_returns = sim_log_returns_test.mean(axis=1)

    tickers = log_cov_matrix.index

    mean_comparison = pd.DataFrame({
        "Historical Mean": mean_log_returns.loc[tickers].to_numpy(),
        "Simulated Mean": sim_mean_log_returns
    }, index=tickers)

    mean_comparison["Difference"] = (
        mean_comparison["Simulated Mean"]
        - mean_comparison["Historical Mean"]
    )

    # Standard error of simulated mean returns
    standard_errors = (
        np.sqrt(np.diag(log_cov_matrix.to_numpy()))
        / np.sqrt(n_samples)
    )

    mean_comparison["Standard Error"] = standard_errors

    # Standardised difference from historical mean
    mean_comparison["Z Score"] = (
        mean_comparison["Difference"]
        / mean_comparison["Standard Error"]
    )
    print(mean_comparison.round(6))

    #Verify expected terminal portfolio value
    initial_values = portfolio.loc[tickers, "market_value"].to_numpy()
    T = trading_days
    daily_mu = mean_log_returns.loc[tickers].to_numpy()
    daily_variances = np.diag(log_cov_matrix.to_numpy())
    stock_terminal_value = initial_values*np.exp(T*(daily_mu + 0.5*daily_variances))
    theoretical_terminal_pf = stock_terminal_value.sum()

    mc_terminal_pf = mean_path[-1]
    terminal_relative_error = abs(theoretical_terminal_pf - mc_terminal_pf) / theoretical_terminal_pf
    print(f"Theoretical Expected Terminal Value: ${theoretical_terminal_pf:,.2f}")
    print(f"MC Expected Terminal Value: ${mc_terminal_pf:,.2f}")
    print(f"Terminal Value Relative Error: {terminal_relative_error:.2%}")

    #Standard error
    terminal_values = paths[:, -1]
    mc_standard_error = (
        terminal_values.std(ddof=1) #ddof 1 for sample std dev
        / np.sqrt(len(terminal_values))
    )

    z_score = (
        mc_terminal_pf - theoretical_terminal_pf
    ) / mc_standard_error

    print(f"MC Standard Error: ${mc_standard_error:,.2f}")
    print(f"Z-score: {z_score:.2f}")
