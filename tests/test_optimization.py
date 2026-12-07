import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from digalpha.backtest import BacktestConfig, evaluate
from digalpha.data import synthetic_panel
from digalpha.factors import compute_factors, neutralize_many
from digalpha.metrics import average_ranks, rank_ic, rank_ic_array


def reference_neutralize(values, cap, sectors):
    """Frozen original estimator, kept only to verify the optimized implementation."""
    result = pd.DataFrame(np.nan, index=values.index, columns=values.columns)
    for date, row in values.iterrows():
        frame = pd.DataFrame({"y": row, "cap": cap.loc[date], "sector": sectors.loc[date]}).dropna()
        frame = frame.loc[np.isfinite(frame.y) & (frame.cap > 0)]
        if len(frame) < 10:
            continue
        y = frame.y.clip(frame.y.quantile(0.02), frame.y.quantile(0.98)).to_numpy()
        size = np.log(frame.cap.to_numpy())
        size = (size - size.mean()) / max(size.std(), 1e-12)
        x = np.column_stack([np.ones(len(frame)), size, pd.get_dummies(frame.sector, drop_first=True, dtype=float)])
        if len(frame) <= x.shape[1] + 2:
            continue
        residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
        if residual.std() > 1e-12:
            result.loc[date, frame.index] = residual / residual.std()
    return result


class OptimizationParityTests(unittest.TestCase):
    def test_batched_neutralization_matches_original_with_different_missing_masks(self):
        rng = np.random.default_rng(44)
        dates, symbols = pd.bdate_range("2022-01-01", periods=35), list(range(30))
        make = lambda x: pd.DataFrame(x, index=dates, columns=symbols)
        cap = make(rng.lognormal(20, 1, (35, 30)))
        sectors = make(np.tile(np.array(["A", "B", "C", "D", "E"] * 6), (35, 1))).astype(object)
        sectors.iloc[3:9, 4:7] = None
        cap.iloc[11:15, 20:25] = np.nan
        signals = {name: make(rng.normal(size=(35, 30))) for name in ("a", "b", "c")}
        signals["a"].iloc[:4] = np.nan
        signals["b"].iloc[10:20, :7] = np.nan
        signals["c"].iloc[4, :] = 5
        actual = neutralize_many(signals, cap, sectors)
        for name, value in signals.items():
            expected = reference_neutralize(value, cap, sectors)
            np.testing.assert_allclose(actual[name], expected, atol=1e-10, rtol=1e-10, equal_nan=True)

    def test_rank_kernel_matches_pandas_for_ties_and_missing_pairs(self):
        rng = np.random.default_rng(29)
        for _ in range(20):
            a, b = rng.integers(0, 8, 60).astype(float), rng.normal(size=60)
            np.testing.assert_allclose(average_ranks(a), pd.Series(a).rank())
            a[:3], b[4:8] = np.nan, np.nan
            self.assertAlmostEqual(rank_ic_array(a, b), rank_ic(pd.Series(a), pd.Series(b)), places=12)

    def test_optimized_pipeline_preserves_original_holdout_metrics(self):
        expected = json.loads((Path(__file__).parent / "fixtures" / "baseline_metrics.json").read_text())
        panel = synthetic_panel(756, 40, 7)
        actual = evaluate(panel, compute_factors(panel), BacktestConfig())
        for name, metrics in expected["holdout_metrics"].items():
            for key, value in metrics.items():
                found = actual["factors"][name]["holdout"]["metrics"][key]
                if value is None:
                    self.assertIsNone(found, f"{name}.{key}")
                else:
                    self.assertAlmostEqual(found, value, places=10, msg=f"{name}.{key}")


if __name__ == "__main__":
    unittest.main()
