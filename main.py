import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

TRADING_DAYS = 252
RISK_FREE_RATE = 0.05
HISTORICAL_LOOKBACK = "3y"

stock_list = {
    "MSFT": 6,    # Technology
    "JNJ": 12,    # Healthcare
    "PG": 20,     # Consumer Staples
    "NEE": 40,    # Utilities
    "XOM": 18,    # Energy
    "JPM": 10,    # Financials
    "CAT": 5,     # Industrials
    "LMT": 5,     # Aerospace & Defence
    "O": 55,      # Real Estate / REIT
    "MCD": 13     # Consumer Discretionary
}


#======================= Calc current portfolio weights===============
data = yf.download(
    tickers=list(stock_list.keys()),
    period="5d",
    auto_adjust=False,
    progress=False
)

close_prices = data["Close"]

latest_close = close_prices.dropna(how="any").iloc[-1]

#calculate current weights in portfolio
portfolio = pd.DataFrame({
    "shares": pd.Series(stock_list),
    "price": latest_close
})

portfolio["market_value"] = portfolio["shares"] * portfolio["price"]
portfolio["weight"] = portfolio["market_value"] / portfolio["market_value"].sum()

#check that portfolio weights sum to 1
assert np.isclose(portfolio["weight"].sum(), 1.0), "Portfolio weights do not sum to 1"
# Check for invalid portfolio data
assert np.isfinite(portfolio[["shares", "price", "market_value", "weight"]].to_numpy()).all(), \
    "Invalid portfolio data detected"

# Check for positive shares and prices
assert (portfolio["shares"] > 0).all(), "Invalid share quantities"
assert (portfolio["price"] > 0).all(), "Invalid stock prices"


print("=============== CURRENT PORTFOLIO WEIGHTS =================")
print(portfolio["weight"])  # Descriptive output; align tickers via .loc before NumPy operations

#========================= Calc historical metrics ===============

historical_data = yf.download(
    tickers=list(stock_list.keys()),
    period=HISTORICAL_LOOKBACK,
    auto_adjust=True,
    progress=False
)

#define historical_prices (already a pandas df format)
historical_prices = historical_data["Close"].dropna(how="any")

#calc historical daily returns (same format as above)
historical_returns = historical_prices.pct_change().dropna()
log_returns = np.log1p(historical_returns) #numpy formula that auto adds 1 to simple returns (bc simple returns = [Pn/P(n-1)] -1)

# Data integrity checks - ensure sufficient data
assert np.isfinite(log_returns.to_numpy()).all(), "Invalid historical log returns detected"
assert len(log_returns) >= 252, "Insufficient historical observations"

#historical data coverage
print("\n=============== HISTORICAL DATA =================")
print(f"Sample Start: {historical_prices.index.min().date()}")
print(f"Sample End: {historical_prices.index.max().date()}")
print(f"Trading Observations: {len(log_returns)}")

mean_returns = historical_returns.mean(axis=0) #default is axis = 0 which calculates mean of columns
std_returns = historical_returns.std(axis=0)

mean_log_returns = log_returns.mean()

#annualised
annual_returns = mean_returns * TRADING_DAYS
annual_volatility = std_returns * np.sqrt(TRADING_DAYS)

cov_matrix = historical_returns.cov() * TRADING_DAYS #multiplied by trading days because this uses annual vol
corr_matrix = historical_returns.corr()


weights = portfolio.loc[cov_matrix.index, "weight"].to_numpy() #ensures that each weight is correctly located in the matrix
assert np.isclose(weights.sum(), 1.0), "Portfolio weights do not sum to 1"
assert np.isfinite(weights).all(), "Invalid portfolio weights detected"

portfolio_vol = np.sqrt(weights @ cov_matrix.to_numpy() @ weights)
sharpe_pf = ((annual_returns*portfolio.loc[annual_returns.index,"weight"]).sum() - RISK_FREE_RATE) / portfolio_vol


#MRC and CRC
cov_weighted = cov_matrix.to_numpy() @ weights #weighted sum of covariance of stocks (wi*cov(i,j))
mrc = cov_weighted / portfolio_vol #marginal contribution to portfolio vol
crc = weights * mrc #component contribution to vol
risk_pct = crc / portfolio_vol #percentage component contribution to entire portfolio risk

#Check that CRC sums to portfolio vol
assert np.isclose(crc.sum(), portfolio_vol), "Risk contributions do not sum to portfolio volatility"

risk_stats = pd.DataFrame({
    "Weight (%)": weights * 100,
    "Average Return (%)" : annual_returns * 100,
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
print(f"Sharpe Ratio: {sharpe_pf:.2f}, assuming risk free rate of {RISK_FREE_RATE:.2%}\n"
      f"Portfolio Volatility: {portfolio_vol:.2%}")


#===================== MONTE CARLO ENGINE ==================================

# MODEL: Multivariate Geometric Brownian Motion (GBM)
#
# Daily log returns: r_t = m + L @ Z_t
# Price process: S_(t+1) = S_t * exp(r_t)
#
# m = historical mean daily log returns
# L = Cholesky factor of daily log-return covariance
# Z_t = independent standard normal shocks, N(0,1)
# L @ L.T = covariance matrix
#
# Assumes constant historical drift and covariance.


#find cov matrix based on log returns for MC sim
log_cov_matrix = log_returns.cov() #don't annualise bc simulating every day
assert set(portfolio.index) == set(log_cov_matrix.index), "Portfolio and covariance tickers differ"


tickers = log_cov_matrix.index

# Check that all covariance tickers have mean returns
assert log_cov_matrix.index.isin(mean_log_returns.index).all(), "Missing mean log returns for one or more stocks"

#Implement cholesky decomposition
L = np.linalg.cholesky(log_cov_matrix)

#reshape mean log returns matrix to match log_cov_matrix order
mu = mean_log_returns.loc[log_cov_matrix.index].to_numpy().reshape(-1, 1) #-1 means numpy to calculate number of rows auto, 1 is to force no. of columns to be 1

rng = np.random.default_rng(42) #42 is the seed number - just used for debugging
n_stocks= len(log_cov_matrix)

all_simulations = []
iterations = 5000
for sim in range(iterations):

    # convert to np array for faster calculations, include copy = True to enable updating of array
    sim_values = portfolio.loc[tickers, "market_value"].to_numpy(dtype=float, copy=True)

    sim_market_value = [sim_values.sum()]
    for i in range(TRADING_DAYS):
        Z = rng.standard_normal(size=(n_stocks,1)) #generate random numbers from a standard normal distribution
        epsilon = L @ Z #shock factor

        #simulate 1 day of returns
        sim_log_returns = mu + epsilon #mean + random shock
        sim_returns = np.expm1(sim_log_returns) #convert to simple returns

        #updating market returns using a simulated portfolio so actual portfolio doesn't get overwritten
        sim_values *= (1 + sim_returns.flatten()) #.flatten() converts matrix into an array
        sim_market_value.append(sim_values.sum()) #.sum() because we want to store the entire pf value, not indiv stocks

    # Stock market values are compounded without daily portfolio rebalancing.
    all_simulations.append(sim_market_value)


paths = np.array(all_simulations) #convert simulations into numpy array

# After all simulations have finished - checks if sims ran correct
assert np.allclose(paths[:, 0], portfolio["market_value"].sum()), "Simulation starting values do not match current portfolio market values"
assert np.isfinite(paths).all(), "Non-finite simulated portfolio values"
assert (paths > 0).all(), "Non-positive simulated portfolio values"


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
plt.show()

path_returns = paths[:,-1]/paths[:,0] -1 #calculate simulated % returns
path_mean = path_returns.mean()
path_std = path_returns.std()
path_median = np.median(path_returns)

plt.hist(path_returns, bins=30)
plt.show()

#========== Risk Metrics and MC simulation analysis ===================
prob_loss = (path_returns < 0).mean()
print("\n=============== SIMULATION RESULTS =================")
print(f"Expected Annual Return: {path_mean:.2%}")
print(f"Simulation Median: {path_median:.2%}")
print(f"Annual Terminal Return Std: {path_std:.2%}")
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

# ================= MODEL VALIDATION =================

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
T = TRADING_DAYS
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
