# Monte Carlo Portfolio Risk Simulation — V1

A Python-based Monte Carlo simulation framework for analysing equity portfolio risk using historical return distributions, Cholesky decomposition and correlated stochastic price processes.

The project aims to quantify potential portfolio outcomes, identify sources of portfolio volatility, and estimate downside risk through thousands of simulated market scenarios.

## 1. Project Overview

This project simulates the future value of a user-defined equity portfolio over a 252-trading-day horizon.

It combines historical portfolio analysis with Monte Carlo simulation to investigate:

- How individual stock holdings contribute to overall portfolio volatility.
- How correlations influence simulated portfolio outcomes.
- The distribution of potential terminal portfolio values and returns.
- The probability and magnitude of portfolio losses and drawdowns.

## 2. Key Features

**Historical portfolio analytics**
- Portfolio allocation based on stock quantities and latest closing prices.
- Annualised historical returns and volatility.
- Historical portfolio Sharpe ratio.
- Correlation and covariance estimation.
- Marginal Risk Contribution (MRC) and Component Risk Contribution (CRC).

**Monte Carlo simulation**
- Multivariate lognormal stock-return model.
- Cholesky decomposition for generating correlated random shocks.
- 5,000 simulations over 252 trading days by default.
- Buy-and-hold portfolio simulation without daily rebalancing.
- Visualisation of simulated portfolio paths and terminal return distributions.

**Risk metrics**
- Expected and median terminal returns.
- Standard deviation of terminal returns.
- Probability of terminal loss.
- 95% Value at Risk (VaR).
- 95% Expected Shortfall (ES).
- Mean and median Maximum Drawdown (MDD).
- Probability of experiencing a drawdown of at least 20%.

## 3. Mathematical Methodology

Historical daily log returns are estimated from aligned equity price observations.

The simulated return vector follows:

**rₜ = μ + LZₜ**

Where:

- **μ** represents the historical mean daily log-return vector.
- **Zₜ** is a vector of independent standard normal random shocks.
- **L** is the Cholesky factor of the daily log-return covariance matrix.
- **LLᵀ = Σ** ensures that the transformed shocks have the specified covariance structure.

Each stock holding is updated by compounding its simulated daily log returns.

The portfolio is treated as buy-and-hold: individual holding values evolve through time, with portfolio weights drifting naturally rather than being rebalanced daily.

## 4. Model Validation

The simulation was tested against its underlying mathematical assumptions using three validation approaches.

| Validation test | Example result |
|---|---|
| Simulated versus target covariance | 0.59% relative Frobenius error |
| Simulated daily mean log returns | Consistent with expected sampling variation |
| Simulated versus analytical expected terminal value | 0.07% relative error |
| Terminal-value standardised error | −0.42 |

The analytical expected terminal portfolio value is calculated as:

**E[Vₚ,ₜ] = Σᵢ Vᵢ,₀ × exp(T(μᵢ + ½σᵢ²))**

This provides an independent benchmark against which the average Monte Carlo terminal portfolio value can be compared.

*Validation figures are from a representative development run and may change when historical market data or portfolio holdings change.*

These tests support the numerical consistency of the implementation. They do not establish predictive accuracy.

## 5. Installation and Usage

1. Download or clone this repository.
2. Install the required Python packages using `pip install -r requirements.txt`.
3. Open `main.py` and modify the `stock_list` dictionary to specify stock tickers and share quantities.
4. Adjust simulation settings, historical lookback period, or risk-free rate if required.
5. Run `python main.py`.

An internet connection is required to retrieve market data through Yahoo Finance.

The program displays historical portfolio statistics, Monte Carlo risk metrics, simulation paths and terminal return distributions.

## 6. Assumptions and Limitations

The V1 model operates under several simplifying assumptions:

- Historical mean log returns are used as estimates of future drift.
- The covariance matrix remains constant throughout the simulated horizon.
- Daily log returns follow a multivariate normal distribution.
- Daily shocks are independent across time.
- Holdings are not rebalanced during simulation.
- Transaction costs, taxes, slippage and portfolio cash flows are excluded.
- All securities must have sufficient overlapping historical price observations.

Consequently, the simulation may underestimate risks associated with structural breaks, volatility clustering, extreme market events and abrupt changes in asset correlations.

The results are model-implied scenarios, not reliable forecasts of future investment performance.

## 7. Future Development

Potential V2 extensions include:

- Modular simulation architecture supporting multiple return-generation models.
- Autoregressive and moving-average time-series models.
- Regime-switching and Markov-based processes.
- Alternative drift and covariance estimation methods.
- Interactive Streamlit portfolio risk dashboard.

## Disclaimer

This project was developed for educational and quantitative research purposes. It does not constitute financial or investment advice.