# Monte Carlo Portfolio Risk Simulation — v1.5

A modular Python toolkit for portfolio construction, Monte Carlo risk analysis and constrained mean–variance optimization. Originally built to analyse the downside risk of buy-and-hold equity portfolios, v1.5 extends the simulation into a decision-support tool for evaluating capital allocation over a finite investment horizon.

## Applied use case: SGX–Fullerton Student Investment Challenge

The simulator was used during the December 2026–January 2027 trading challenge to evaluate a Singapore equity portfolio and assess the trade-off between expected return and downside risk over a short competition horizon (38 trading days at the initial modelling stage).

### Initial investment thesis: a defensive portfolio

The initial strategy prioritised **capital preservation and risk-adjusted returns** over maximising raw upside. The idea was to begin with diversified Singapore-listed businesses across defensive sectors such as healthcare, telecommunications, infrastructure and selected REITs, retaining uninvested cash for flexibility. Relatively resilient businesses and less-than-perfect correlations could help limit portfolio volatility, although no sector is inherently immune to losses.

The simulator translated this qualitative thesis into quantitative questions:

- What was the distribution of possible holding-period returns, and how likely was a loss?
- How large could adverse outcomes and intra-period drawdowns be?
- Which holdings contributed disproportionately to portfolio volatility?
- How did the current allocation compare with an equal-weight alternative?

The model was configured using a one-year historical estimation window and the remaining competition trading days, rather than treating the short competition horizon as a full year. The initial risk-free benchmark was 2.09% annualized, scaled to approximately 0.315% over 38 trading days. Actual idle cash was modelled separately, using its credited rate (zero if none).

Illustrative output from a 38-day development run:

| Equity portfolio | Model-implied expected return | Model-implied terminal volatility |
|---|---:|---:|
| Current allocation | 2.28% | 5.58% |
| Equal-weight comparison | 2.22% | 5.27% |

These historical development estimates are not realized competition results or a claim of outperformance. They show why it is useful to assess return and risk jointly: the marginal expected return of the current portfolio came with higher estimated volatility.

### Efficient frontier: checking capital allocation

The next step was to ask whether the initial weights were **mean–variance efficient** under the model and allocation constraints. Instead of treating the Monte Carlo simulation solely as a risk report, v1.5 retains every stock's simulated terminal return in every scenario. Those common scenarios allow alternative buy-and-hold weights to be compared using the same estimated joint return distribution.

The workflow:

1. Calculate the simulated holding-period mean return vector and covariance matrix from the individual stock terminal returns.
2. Compute the minimum-variance portfolio under long-only, fully invested equity-sleeve bounds (including a 10% per-stock equity-sleeve cap in the challenge analysis).
3. Construct the efficient frontier by minimizing variance at a sequence of feasible target expected returns using SciPy's SLSQP optimizer.
4. Compare the existing equity allocation with the equal-weight and minimum-variance portfolios, and solve for the lowest-variance allocation meeting the current portfolio's expected return. A lower-volatility solution would indicate room for improvement **conditional on the model**.
5. Overlay a theoretical capital allocation line and identify the highest-Sharpe frontier grid point. Print the candidate weights and differences from existing holdings to support reallocation decisions.

The portfolio's cash balance was then incorporated into the simulated whole-account paths and plotted separately from the equity-only frontier. The optimizer's equity-sleeve cap should not be confused with a cap on total account capital; if a competition rule uses total account value, the constraint must be adapted accordingly. Similarly, the theoretical risk-free line is not a statement about what idle competition cash actually earns.

This analysis was a check on the allocation, not an automatic trading signal. Market catalysts, rate sensitivity, liquidity, transaction costs and the limitations of historical estimates still matter. No exact live position sizes are required to demonstrate the workflow.

## What's new in v1.5

- Modular data retrieval, scenario generation, risk reporting and optimization.
- Configurable simulation horizon, dated historical lookback and risk-free benchmark.
- 10,000 reproducible simulations by default (random seed 42).
- Per-asset terminal-return scenarios for consistent portfolio comparisons.
- Constrained efficient frontier, minimum variance, target-return allocation, highest-Sharpe grid point and capital allocation line.
- Whole-account simulation with idle cash and separate cash return assumptions.
- Board-lot-aware share allocation helper with residual cash calculation.
- Offline numerical tests and analytical simulation validation.

## Methodology

### Historical estimation and Monte Carlo

Historical adjusted daily prices are aligned across the selected tickers. Daily log returns estimate the mean vector and covariance matrix; unadjusted closing prices determine initial position values.

Each simulated day follows:

`r_t = μ + L z_t,   LLᵀ = Σ,   z_t ~ N(0, I)`

where μ is the daily mean log-return vector, Σ is the daily log-return covariance and L is its Cholesky factor. Individual holdings evolve by multiplying by exp(r_t). Daily shocks are independent over time but correlated across assets. Positions are held without daily rebalancing.

Terminal asset returns form an iterations-by-assets matrix R. For equity weights w, scenario portfolio returns are Rw. The simulated mean and standard deviation of those returns are used for the frontier; they are **holding-period** quantities, not annualized daily estimates.

### Constrained portfolio optimization

Given the scenario mean vector m and covariance C, the program solves:

```text
minimize    wᵀ C w
subject to  sum(w) = 1
            minimum_weight <= w_i <= maximum_weight
            wᵀ m >= target_return   (optional)
```

The target is a minimum required expected return. If it lies below the minimum-variance portfolio's return, the optimum can exceed it; if it exceeds the feasible maximum, it cannot be met. The capital allocation line uses the highest estimated Sharpe ratio among a finite frontier grid, not an exact continuous tangency optimization. The Sharpe benchmark is scaled to the same horizon as the simulated returns.

### Risk metrics

- Historical horizon-scaled returns, volatility, Sharpe ratio, marginal and component risk contributions.
- Mean and median terminal return, terminal volatility and probability of loss.
- 95% VaR (loss threshold, floored at zero) and expected shortfall (negative average of the worst 5% of returns).
- Mean and median maximum drawdown, probability of at least a 20% drawdown, and probability of at least a 20% terminal loss.
- Whole-account simulated Sharpe ratio and account allocation.

### Validation

The implementation compares simulated daily shock covariance and mean log returns against their inputs, checks the portfolio path against the weighted per-asset scenario returns, and compares the Monte Carlo average terminal value with its analytical benchmark:

`E[V(T)] = Σ_i V_i(0) exp(T (μ_i + 0.5 σ_i²))`

These checks establish numerical consistency, not predictive accuracy.

## Visual examples

The following figures were generated for the original v1 demonstration (5,000 simulations, 252 trading days, diversified US equities). They are retained to illustrate the simulation outputs, not the challenge portfolio.

![Simulated portfolio paths](images/simulation_paths.png)

![Terminal return distribution](images/terminal_distribution.png)

v1.5 additionally plots the constrained efficient frontier with current, equal-weight, minimum-variance, target-return and highest-Sharpe points, and the whole-account position including cash.

## Installation and usage

```bash
git clone https://github.com/samuellimzy-cloud/MonteCarloDashboard.git
cd MonteCarloDashboard
python -m pip install -r requirements.txt
python main.py
```

The public example uses the original diversified US equity holdings, a 38-day horizon, a 20% equity-sleeve cap and an illustrative risk-free rate. Edit the settings and `stock_list` in `main.py`, then enter the uninvested cash when prompted. Use a consistent quote currency throughout. Set `LOOKBACK_DT` for an as-of-date analysis or leave it blank for recent data. Choose feasible weight bounds: number of assets × minimum weight must be at most 1, and number of assets × cap must be at least 1.

To size positions by allocation percentage and board lot, edit the illustrative inputs in `allocate_shares.py` and run:

```bash
python allocate_shares.py           # illustrative prices
python allocate_shares.py --latest  # recent common unadjusted closes
python -m unittest discover -s tests -v
```

Yahoo Finance access is required to retrieve market data for the main program and the optional latest-price allocation mode. The numerical tests use fixed synthetic inputs and do not require market data.

## Project structure

| File | Purpose |
|---|---|
| `main.py` | Public simulation and optimization workflow |
| `portfolio.py` | Historical price retrieval and current market-value weights |
| `simulation.py` | Correlated buy-and-hold paths, terminal asset scenarios and idle cash |
| `analysis.py` | Historical metrics, risk reports and validation |
| `efficient_frontier.py` | Mean–variance optimization and frontier/CAL plotting |
| `allocate_shares.py` | Percentage-to-share conversion with board lots |
| `tests/test_models.py` | Offline mathematical consistency checks |

## Assumptions and limitations

- Historical drift and covariance are estimates; sampling error and structural changes may substantially affect outcomes.
- Gaussian daily log returns, constant covariance and independent daily shocks exclude volatility clustering, fat tails and regime shifts.
- Adjusted historical prices are used for return estimation; explicit dividend cash flows, taxes, transaction costs, market impact, FX and liquidity are not separately modelled.
- Optimization uses a fixed universe, long-only weights, no turnover penalty, and continuous allocations. Board-lot sizing is a separate step, so rounded holdings may deviate from the optimized weights.
- Equity-only frontier results are not directly comparable with whole-account allocations unless cash and its return are handled consistently.
- Current prices and Yahoo data can change. This is a research and educational model, not a guarantee of future performance.

## Next steps: v2

Extend the modular architecture to support AR/MA/ARMA return processes, volatility dynamics such as GARCH, regime-switching models, alternative estimation methods, and an interactive dashboard. Compare models using out-of-sample evaluation rather than assuming greater complexity improves predictive accuracy.

---

Developed by Samuel Lim for quantitative finance research and portfolio risk analysis. This project is for educational purposes and does not constitute investment advice.
