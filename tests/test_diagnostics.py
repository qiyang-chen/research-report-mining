import dataclasses
import unittest

import numpy as np
import pandas as pd

from digalpha.backtest import BacktestConfig
from digalpha.data import prefix_panel, synthetic_panel
from digalpha.diagnostics import development_cutoff, signal_diagnostics
from digalpha.quality import audit_panel
from digalpha.statistics import simultaneous_mean_bands


class DataQualityTests(unittest.TestCase):
    def test_detects_interior_gap_stale_run_and_jump_without_repairing_prices(self):
        panel = synthetic_panel(400, 20)
        panel.close.iloc[100, 0] = np.nan
        panel.close.iloc[120:130, 1] = panel.close.iloc[119, 1]
        panel.close.iloc[180, 2] *= 3
        original = panel.close.copy()
        report = audit_panel(panel)
        codes = {issue["code"] for issue in report["issues"]}
        self.assertTrue({"INTERIOR_PRICE_GAPS", "STALE_TOTAL_RETURN_PRICES", "LARGE_ADJUSTED_RETURN_JUMPS"} <= codes)
        self.assertEqual(report["interior_price_gaps"], 1)
        self.assertGreaterEqual(report["longest_unchanged_return_run"], 10)
        pd.testing.assert_frame_equal(panel.close, original)

    def test_listing_boundary_missingness_is_not_an_interior_gap(self):
        panel = synthetic_panel(400, 20)
        panel.close.iloc[:30, 0] = np.nan
        panel.close.iloc[-30:, 1] = np.nan
        report = audit_panel(panel)
        self.assertEqual(report["interior_price_gaps"], 0)
        self.assertEqual(report["field_quality"]["total_return_close"]["missing_while_eligible"], 60)

    def test_absent_industry_portfolio_fundamentals_are_expected_not_invented(self):
        panel = synthetic_panel(400, 12)
        panel.market_cap.loc[:, :] = np.nan
        panel.dollar_volume.loc[:, :] = np.nan
        panel.sector.loc[:, :] = None
        report = audit_panel(panel, BacktestConfig(universe_mode="research_portfolio"))
        self.assertFalse(report["field_quality"]["market_cap"]["required_for_this_mode"])
        self.assertFalse(any(issue["code"] == "MISSING_REQUIRED_FIELD" for issue in report["issues"]))
        self.assertTrue(panel.market_cap.isna().all().all())

    def test_blank_or_invalid_date_axes_are_rejected_explicitly(self):
        panel = synthetic_panel(400, 20)
        malformed = dataclasses.replace(panel, close=panel.close.set_axis(range(400)))
        with self.assertRaisesRegex(ValueError, "DatetimeIndex"):
            malformed.validate()
        malformed = dataclasses.replace(panel, close=panel.close.set_axis(panel.close.index + pd.Timedelta(hours=16)))
        with self.assertRaisesRegex(ValueError, "daily exchange dates"):
            malformed.validate()

    def test_audit_symbol_details_are_bounded(self):
        panel = synthetic_panel(400, 20)
        panel.close.iloc[100, :10] = np.nan
        report = audit_panel(panel, detail_limit=3)
        self.assertEqual(len(report["symbol_details"]), 3)
        self.assertEqual(report["additional_flagged_symbols"], 7)


class SignalDiagnosticTests(unittest.TestCase):
    def scores(self, panel):
        raw = panel.close / panel.close.shift(21) - 1
        return {"momentum": raw, "identical_copy": raw.copy(), "negative": -raw}

    def test_horizon_labels_are_nonoverlapping_and_precede_holdout(self):
        panel = synthetic_panel(1008, 20)
        report = signal_diagnostics(panel, self.scores(panel), horizons=(1, 5, 21), delays=(1, 5), bootstrap_repeats=99)
        self.assertLess(report["last_label_exit"], report["holdout_start"])
        positions = panel.close.index.get_indexer(pd.to_datetime(report["signal_dates"]))
        self.assertTrue((np.diff(positions) >= 21).all())
        self.assertEqual(report["development_data_audit"]["end"], str(panel.close.index[development_cutoff(panel, BacktestConfig()) - 1].date()))

    def test_future_data_changes_do_not_change_any_development_diagnostics(self):
        panel = synthetic_panel(1008, 20)
        first = signal_diagnostics(panel, self.scores(panel), horizons=(1, 5, 21), delays=(1, 5), bootstrap_repeats=99)
        cut = development_cutoff(panel, BacktestConfig())
        changed = dataclasses.replace(panel, close=panel.close.copy(), market_cap=panel.market_cap.copy())
        changed.close.iloc[cut:] = np.nan
        changed.market_cap.iloc[cut:] *= 100
        second = signal_diagnostics(changed, self.scores(changed), horizons=(1, 5, 21), delays=(1, 5), bootstrap_repeats=99)
        self.assertEqual(first, second)

    def test_redundancy_uses_within_date_rank_correlation(self):
        panel = synthetic_panel(1008, 20)
        report = signal_diagnostics(panel, self.scores(panel), horizons=(5, 21), delays=(1,), bootstrap_repeats=99)
        pairs = {(pair["left"], pair["right"]): pair["mean_cross_sectional_rank_correlation"]
                 for pair in report["cross_signal_rank_correlations"]}
        self.assertAlmostEqual(pairs[("momentum", "identical_copy")], 1)
        self.assertAlmostEqual(pairs[("momentum", "negative")], -1)

    def test_signal_cannot_claim_the_return_before_its_execution(self):
        panel = synthetic_panel(600, 20)
        panel.close.loc[:, :] = 100
        panel.close.iloc[253:] = 100 + np.arange(20) * 5
        scores = pd.DataFrame(np.tile(np.arange(20), (600, 1)), index=panel.close.index, columns=panel.close.columns)
        report = signal_diagnostics(panel, {"test": scores}, horizons=(1,), delays=(1,), bootstrap_repeats=99)
        self.assertIsNone(report["signals"]["test"]["horizon_delay_grid"][0]["rank_ic_mean"])

    def test_monotonic_positive_control_is_detected(self):
        panel = synthetic_panel(600, 20)
        rates = np.linspace(-0.001, 0.001, 20)
        panel.close.loc[:, :] = 100 * np.exp(np.arange(600)[:, None] * rates)
        scores = pd.DataFrame(np.tile(rates, (600, 1)), index=panel.close.index, columns=panel.close.columns)
        config = BacktestConfig(min_market_cap=0, min_dollar_volume=0)
        report = signal_diagnostics(panel, {"known": scores}, config, horizons=(1, 5), delays=(1, 5), bootstrap_repeats=99)
        for cell in report["signals"]["known"]["horizon_delay_grid"]:
            self.assertAlmostEqual(cell["rank_ic_mean"], 1)

    def test_duplicate_grid_and_short_development_slice_fail_clearly(self):
        panel = synthetic_panel(400, 20)
        with self.assertRaisesRegex(ValueError, "duplicates"):
            signal_diagnostics(panel, self.scores(panel), horizons=(1, 1))
        with self.assertRaisesRegex(ValueError, "six common"):
            signal_diagnostics(panel, self.scores(panel))

    def test_long_daily_diagnostic_is_bounded_without_overlapping_labels(self):
        panel = synthetic_panel(5000, 10)
        report = signal_diagnostics(panel, {"momentum": self.scores(panel)["momentum"]},
                                    horizons=(1,), delays=(1,), bootstrap_repeats=99)
        self.assertLessEqual(len(report["signal_dates"]), 2000)
        self.assertGreaterEqual(report["nonoverlapping_sample_stride"], 1)
        self.assertLess(report["last_label_exit"], report["holdout_start"])


class SimultaneousBandTests(unittest.TestCase):
    def test_larger_family_cannot_shrink_the_shared_column_band(self):
        values = np.random.default_rng(193).normal(size=(100, 12))
        one = simultaneous_mean_bands(values[:, :1], repeats=199)
        many = simultaneous_mean_bands(values, repeats=199)
        self.assertGreaterEqual(many["critical_value"], one["critical_value"])
        self.assertLessEqual(many["bands"][0]["low_95"], one["bands"][0]["low_95"])
        self.assertGreaterEqual(many["bands"][0]["high_95"], one["bands"][0]["high_95"])

    def test_incomplete_columns_are_explicitly_excluded(self):
        values = np.random.default_rng(194).normal(size=(100, 3))
        values[4, 2] = np.nan
        result = simultaneous_mean_bands(values, repeats=99)
        self.assertEqual(result["family_size"], 2)
        self.assertEqual(result["excluded_columns"], [2])
        self.assertIsNone(result["bands"][2])

    def test_constant_positive_control_has_finite_degenerate_band(self):
        result = simultaneous_mean_bands(np.ones((20, 2)), repeats=99)
        self.assertEqual(result["bands"][0], {"mean": 1.0, "low_95": 1.0, "high_95": 1.0})


if __name__ == "__main__":
    unittest.main()
