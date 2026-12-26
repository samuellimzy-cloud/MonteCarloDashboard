"""Buy-and-hold Monte Carlo simulation using correlated daily log returns."""

import numpy as np

from distributions import NormalDistribution


def simulate_paths(portfolio, mean_log_returns, log_cov_matrix,
                   trading_days, iterations=10_000, seed=42,
                   *, distribution=None):
    """Return (paths, terminal_returns) for the supplied equity positions.

    portfolio is a ticker-indexed DataFrame with a positive market_value
    per stock. mean_log_returns and log_cov_matrix are the historical daily
    log-return mean Series and covariance DataFrame, respectively.

    paths has shape (iterations, trading_days + 1), including day zero.
    terminal_returns has shape (iterations, number of stocks). Its columns
    follow log_cov_matrix.index. Returns are simple holding-period returns.
    """

    #Random shocks follow normdist by default
    if distribution is None:
        distribution = NormalDistribution()

    tickers = log_cov_matrix.index
    for labels in (portfolio.index, mean_log_returns.index, log_cov_matrix.columns):
        if not labels.is_unique or not tickers.is_unique or set(labels) != set(tickers):
            raise ValueError("Inputs must contain the same unique tickers.")
    if len(tickers) == 0 or iterations < 1 or trading_days < 1:
        raise ValueError("Supply at least one ticker, simulation and trading day.")

    initial_values = portfolio.loc[tickers, "market_value"].to_numpy(dtype=float)
    mu = mean_log_returns.loc[tickers].to_numpy(dtype=float).reshape(-1, 1)
    cov = log_cov_matrix.loc[tickers, tickers].to_numpy(dtype=float)
    if not np.isfinite(initial_values).all() or (initial_values <= 0).any():
        raise ValueError("Each stock must have a positive, finite starting value.")
    if not np.isfinite(mu).all() or not np.isfinite(cov).all():
        raise ValueError("Daily log-return means and covariances must be finite.")
    if not np.allclose(cov, cov.T, rtol=1e-10, atol=1e-14):
        raise ValueError("The covariance matrix must be symmetric.")

    L = np.linalg.cholesky(cov)
    rng = np.random.default_rng(seed)
    n_stocks = len(tickers)
    paths = np.empty((iterations, trading_days + 1))
    terminal_returns = np.empty((iterations, n_stocks))
    paths[:, 0] = initial_values.sum()

    for sim in range(iterations):
        sim_values = initial_values.copy()
        for day in range(1, trading_days + 1):
            Z = distribution.generate(rng,n_stocks)
            sim_log_returns = mu + L @ Z
            sim_returns = np.expm1(sim_log_returns).ravel()
            sim_values *= 1 + sim_returns
            paths[sim, day] = sim_values.sum()

        # Capture each stock once, after compounding the entire path.
        terminal_returns[sim] = sim_values / initial_values - 1

    return paths, terminal_returns

def idle_cash(equity_paths, cash_balance, annual_cash_rate=0.0):
    """Return daily account values including cash, using simple interest."""
    if not np.isfinite(cash_balance) or cash_balance < 0:
        raise ValueError("Cash balance must be finite and nonnegative.")
    if not np.isfinite(annual_cash_rate):
        raise ValueError("Annual cash rate must be finite.")

    days = np.arange(equity_paths.shape[1])
    cash_by_day = cash_balance * (1 + annual_cash_rate * days / 252)

    return equity_paths + cash_by_day