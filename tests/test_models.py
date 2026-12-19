"""Offline checks for portfolio math and position sizing."""
import unittest

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from allocate_shares import allocate_shares
from efficient_frontier import build_frontier, minimum_variance_weights, portfolio_stats
from simulation import idle_cash, simulate_paths


class ModelTests(unittest.TestCase):
    def test_simulation_and_cash(self):
        tickers = ["A", "B"]
        portfolio = pd.DataFrame({"market_value": [60, 40]}, index=tickers)
        mu = pd.Series([0.0004, 0.0002], index=tickers)
        cov = pd.DataFrame([[0.0001, 0.00003], [0.00003, 0.0002]],
                           index=tickers, columns=tickers)
        paths, returns = simulate_paths(portfolio, mu, cov, 20, iterations=4000)
        self.assertEqual(paths.shape, (4000, 21))
        np.testing.assert_allclose(paths[:, 0], 100)
        np.testing.assert_allclose(returns @ np.array([0.6, 0.4]), paths[:, -1] / 100 - 1)
        np.testing.assert_allclose(idle_cash(paths, 25) - paths, 25)
        analytical = np.dot([60, 40], np.exp(20 * (mu + np.diag(cov) / 2)))
        terminal = paths[:, -1]
        self.assertLess(abs(terminal.mean() - analytical), 4 * terminal.std(ddof=1) / np.sqrt(len(terminal)))

    def test_frontier(self):
        rng = np.random.default_rng(42)
        scenarios = pd.DataFrame(rng.normal([.01, .025, .04], [.04, .06, .09],
                                             size=(3000, 3)), columns=list("ABC"))
        weights = minimum_variance_weights(scenarios, cap=.6)
        self.assertAlmostEqual(weights.sum(), 1)
        self.assertTrue(weights.between(-1e-8, .6 + 1e-8).all())
        equal = pd.Series(1/3, index=scenarios.columns)
        self.assertLessEqual(portfolio_stats(scenarios, weights)[1], portfolio_stats(scenarios, equal)[1])
        frontier = build_frontier(scenarios, cap=.6)
        self.assertTrue((frontier.expected_return.diff().dropna() >= -1e-8).all())
        self.assertTrue((frontier.volatility.diff().dropna() >= -1e-8).all())
        target = frontier.expected_return.iloc[len(frontier)//2]
        targeted = minimum_variance_weights(scenarios, cap=.6, target_return=target)
        self.assertGreaterEqual(portfolio_stats(scenarios, targeted)[0], target - 1e-8)
        with self.assertRaises(ValueError):
            minimum_variance_weights(scenarios, cap=.6, target_return=1)

    def test_lot_sizing(self):
        shares, cash = allocate_shares(1000, {"A": 45, "B": 40},
                                       {"A": 3, "B": 7}, {"A": 10, "B": 5})
        self.assertEqual(shares, {"A": 150, "B": 55})
        self.assertEqual(cash, 165)


if __name__ == "__main__":
    unittest.main()
