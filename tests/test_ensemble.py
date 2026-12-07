import dataclasses
import unittest

import numpy as np
import pandas as pd

from digalpha.backtest import BacktestConfig
from digalpha.data import synthetic_panel
from digalpha.ensemble import lagged_ridge_signals


class CausalEnsembleTests(unittest.TestCase):
    def features(self, panel):
        return {"short": panel.close / panel.close.shift(5) - 1,
                "long": panel.close.shift(5) / panel.close.shift(21) - 1}

    def test_fit_trace_uses_only_realized_training_labels(self):
        panel = synthetic_panel(400, 20)
        signals, definitions = lagged_ridge_signals(panel, self.features(panel), BacktestConfig(horizon=5),
                                                    penalties=(1,), minimum_train_periods=6)
        trace = definitions["ridge_rank_alpha_1"]["fit_trace"]
        self.assertTrue(trace)
        self.assertTrue(all(row["last_training_exit"] <= row["signal_date"] for row in trace))
        self.assertTrue(all(row["training_periods"] >= 6 for row in trace))
        self.assertTrue(np.isfinite(signals["ridge_rank_alpha_1"].dropna().to_numpy()).all())

    def test_future_mutation_does_not_change_existing_predictions(self):
        panel = synthetic_panel(400, 20)
        config = BacktestConfig(horizon=5)
        original, _ = lagged_ridge_signals(panel, self.features(panel), config, penalties=(1,), minimum_train_periods=6)
        changed = dataclasses.replace(panel, close=panel.close.copy())
        changed.close.iloc[350:] *= np.exp(np.linspace(0, 2, 50)[:, None] * np.linspace(-1, 1, 20))
        after, _ = lagged_ridge_signals(changed, self.features(changed), config, penalties=(1,), minimum_train_periods=6)
        pd.testing.assert_frame_equal(original["ridge_rank_alpha_1"].iloc[:350], after["ridge_rank_alpha_1"].iloc[:350])

    def test_prefix_truncation_keeps_even_latest_available_predictions(self):
        panel = synthetic_panel(400, 20)
        config = BacktestConfig(horizon=5)
        full, _ = lagged_ridge_signals(panel, self.features(panel), config, penalties=(1,), minimum_train_periods=6)
        fields = ("close", "dollar_volume", "market_close", "market_cap", "sector", "eligible")
        prefix = dataclasses.replace(panel, **{name: getattr(panel, name).iloc[:353] for name in fields})
        partial, _ = lagged_ridge_signals(prefix, self.features(prefix), config, penalties=(1,), minimum_train_periods=6)
        pd.testing.assert_frame_equal(full["ridge_rank_alpha_1"].iloc[:353], partial["ridge_rank_alpha_1"])


if __name__ == "__main__":
    unittest.main()
