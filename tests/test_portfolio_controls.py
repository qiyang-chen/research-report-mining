import dataclasses
import unittest

import numpy as np

from digalpha.backtest import BacktestConfig, run_segment
from digalpha.data import synthetic_panel
from digalpha.execution import ExecutionContext, portfolio_weights, weights_array


class PortfolioControlTests(unittest.TestCase):
    def test_neutral_portfolio_obeys_size_sector_and_net_constraints(self):
        panel = synthetic_panel(400, 60)
        config = BacktestConfig(portfolio_method="neutral_rank")
        sample = ExecutionContext(panel, config).sample(252)
        scores = np.random.default_rng(124).normal(size=60) + sample["logsize"]
        weights = portfolio_weights(scores, sample, np.zeros(60), config)
        self.assertAlmostEqual(np.abs(weights).sum(), 1, places=12)
        self.assertAlmostEqual(weights.sum(), 0, places=12)
        self.assertAlmostEqual(np.dot(weights, sample["logsize"]), 0, places=11)
        for sector in np.unique(sample["sector_codes"]):
            self.assertAlmostEqual(weights[sample["sector_codes"] == sector].sum(), 0, places=12)

    def test_uniform_position_cap_preserves_neutrality(self):
        panel = synthetic_panel(400, 30)
        config = BacktestConfig(portfolio_method="neutral_rank", max_asset_weight=0.01)
        sample = ExecutionContext(panel, config).sample(252)
        scores = np.random.default_rng(125).normal(size=30)
        weights = portfolio_weights(scores, sample, np.zeros(30), config)
        self.assertLessEqual(np.abs(weights).max(), 0.010000000001)
        self.assertLess(np.abs(weights).sum(), 1)
        self.assertAlmostEqual(np.dot(weights, sample["logsize"]), 0, places=11)

    def test_buffer_reduces_churn_for_a_boundary_swap(self):
        scores = np.arange(20, dtype=float)
        previous = weights_array(scores, 0.2)
        changed = scores.copy()
        changed[15], changed[16] = changed[16], changed[15]
        ordinary = weights_array(changed, 0.2)
        buffered = portfolio_weights(changed, {}, previous, BacktestConfig(portfolio_method="buffered_quantile"))
        self.assertLess(np.abs(buffered - previous).sum(), np.abs(ordinary - previous).sum())
        self.assertAlmostEqual(buffered.sum(), 0)
        self.assertAlmostEqual(np.abs(buffered).sum(), 1)

    def test_buffer_does_not_retain_a_missing_signal(self):
        scores = np.arange(20, dtype=float)
        previous = weights_array(scores, 0.2)
        scores[-1] = np.nan
        weights = portfolio_weights(scores, {}, previous, BacktestConfig(portfolio_method="buffered_quantile"))
        self.assertEqual(weights[-1], 0)

    def test_neutral_stock_portfolio_rejects_missing_fundamental_mode(self):
        with self.assertRaisesRegex(ValueError, "point-in-time"):
            BacktestConfig(portfolio_method="neutral_rank", universe_mode="research_portfolio").validate()

    def test_full_engine_reports_position_cap_and_neutral_exposures(self):
        panel = synthetic_panel(400, 60)
        scores = panel.close / panel.close.shift(21) - 1
        config = BacktestConfig(portfolio_method="neutral_rank", max_asset_weight=0.03)
        run = run_segment(panel, scores, [252, 273, 294], config)
        self.assertLessEqual(run["metrics"]["max_abs_asset_weight"], 0.030000000001)
        self.assertLess(run["metrics"]["max_abs_size_exposure"], 1e-10)
        self.assertLess(run["metrics"]["max_abs_sector_exposure"], 1e-10)


if __name__ == "__main__":
    unittest.main()
