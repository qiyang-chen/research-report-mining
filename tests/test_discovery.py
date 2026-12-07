import dataclasses
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from digalpha.backtest import BacktestConfig, run_segment
from digalpha.data import synthetic_panel
from digalpha.discovery import candidate_specs, chronological_plan, generate_candidates, run_discovery
from digalpha.experiments import register_plan
from digalpha.industry import parse_industry_zip
from digalpha.statistics import max_stat_bootstrap, mean_confidence_interval
from digalpha.storage import BoundedStore


class DiscoveryTests(unittest.TestCase):
    def test_grid_is_bounded_fixed_and_directions_not_fitted(self):
        self.assertEqual(len(candidate_specs()), 20)
        self.assertEqual(len({spec.name for spec in candidate_specs()}), 20)
        panel = synthetic_panel(400, 20)
        signals, definitions = generate_candidates(panel)
        self.assertEqual(len(signals), 21)
        self.assertEqual(set(signals), set(definitions))

    def test_validation_training_and_holdout_labels_do_not_cross_boundaries(self):
        config = BacktestConfig()
        plan = chronological_plan(2520, config)
        for train, validation in zip(plan["train_prefixes"], plan["validation_blocks"]):
            self.assertLess(max(train) + config.horizon + 1, min(validation))
        self.assertLess(max(plan["development"]) + config.horizon + 1, min(plan["holdout"]))

    def test_future_prices_cannot_change_selected_candidate(self):
        panel = synthetic_panel(1260, 20, seed=91)
        config = BacktestConfig()
        def signals(p):
            raw = p.close.shift(21) / p.close.shift(126) - 1
            return {"positive": raw, "negative": -raw}
        first = run_discovery(panel, config, candidates=signals(panel), bootstrap_repeats=99)
        changed = dataclasses.replace(panel, close=panel.close.copy())
        split = chronological_plan(len(panel.close), config)["split"]
        scale = np.exp(np.linspace(0, 1, len(panel.close) - split)[:, None] * np.linspace(-1, 1, 20))
        changed.close.iloc[split:] *= scale
        second = run_discovery(changed, config, candidates=signals(changed), bootstrap_repeats=99)
        self.assertEqual(first["selected_using_development_only"], second["selected_using_development_only"])
        self.assertEqual(first["development"], second["development"])
        self.assertNotEqual(first["holdout"], second["holdout"])

    def test_reused_holdout_is_recorded(self):
        panel = synthetic_panel(1260, 20)
        with tempfile.TemporaryDirectory() as directory:
            store = BoundedStore(Path(directory))
            first = register_plan(store, panel, BacktestConfig(), {"test": {}}, {"url": "https://example.test/data"})
            second = register_plan(store, panel, BacktestConfig(cost_bps=25), {"other": {}}, {"url": "https://example.test/data"})
            self.assertEqual(first["prior_overlapping_holdout_plans"], [])
            self.assertEqual(second["prior_overlapping_holdout_plans"], [first["plan_id"]])

    def test_fixed_holdout_date_is_respected(self):
        panel = synthetic_panel(2520, 20)
        cutoff = panel.close.index[1800]
        plan = chronological_plan(2520, BacktestConfig(), dates=panel.close.index, holdout_start=cutoff)
        self.assertEqual(plan["split"], 1800)
        self.assertGreaterEqual(min(plan["holdout"]), 1800)


class StatisticalControlsTests(unittest.TestCase):
    def test_zero_mean_candidates_not_discovered_as_significant(self):
        rng = np.random.default_rng(121)
        returns = rng.normal(0, 0.02, (120, 16))
        returns -= returns.mean(axis=0)
        result = max_stat_bootstrap(returns, repeats=199)
        self.assertTrue(all(value > 0.05 for value in result["familywise_p"]))

    def test_strong_control_signal_is_detected_among_noise(self):
        rng = np.random.default_rng(122)
        returns = rng.normal(0, 0.01, (120, 16))
        returns[:, 5] += 0.03
        result = max_stat_bootstrap(returns, repeats=199)
        self.assertLessEqual(result["familywise_p"][5], 0.01)

    def test_interval_reports_insufficient_sample(self):
        self.assertIsNone(mean_confidence_interval([0.1, 0.2])["low_95"])


class IndustryDataTests(unittest.TestCase):
    def archive(self, sentinel=False):
        names = [f"sector{i}" for i in range(12)]
        header = "," + ",".join(names)
        row1 = "19900102," + ",".join(["-99.99" if sentinel else "1"] * 12)
        row2 = "19900103," + ",".join(["2"] * 12)
        text = "Notes\nAverage Value Weighted Returns -- Daily\n" + header + "\n" + row1 + "\n" + row2
        text += "\n\nAverage Equal Weighted Returns -- Daily\n" + header + "\n19900102," + ",".join(["99"] * 12)
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("industry.csv", text)
        return buffer.getvalue()

    def test_streamed_parser_selects_only_value_weighted_block(self):
        frame = parse_industry_zip(self.archive())
        self.assertEqual(frame.shape, (2, 12))
        self.assertAlmostEqual(frame.iloc[0, 0], 0.01)
        self.assertAlmostEqual(frame.iloc[1, 0], 0.02)

    def test_source_missing_return_sentinels_rejected(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            parse_industry_zip(self.archive(True))

    def test_portfolio_mode_does_not_invent_stock_exposures(self):
        panel = synthetic_panel(400, 12)
        panel.market_cap.loc[:, :] = np.nan
        panel.dollar_volume.loc[:, :] = np.nan
        panel.sector.loc[:, :] = None
        scores = pd.DataFrame(np.tile(np.arange(12), (400, 1)), index=panel.close.index, columns=panel.close.columns)
        config = BacktestConfig(universe_mode="research_portfolio")
        result = run_segment(panel, scores, [252], config)
        self.assertGreater(result["periods"][0]["held_count"], 0)
        self.assertIsNone(result["periods"][0]["portfolio_size_exposure"])
        self.assertIsNone(result["metrics"]["max_abs_sector_exposure"])


if __name__ == "__main__":
    unittest.main()
