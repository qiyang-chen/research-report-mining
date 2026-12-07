import dataclasses
import copy
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from digalpha.experiments import register_study_plan
from digalpha.factor_data import FACTORS, monthly_inputs, parse_factor_archive
from digalpha.report import render_report
from digalpha.replay import verify_volatility_record
from digalpha.statistics import paired_sharpe_intervals
from digalpha.storage import BoundedStore
from digalpha.volatility import (VolatilityConfig, calibrated_weights, overlay_return_series,
                                overlay_specs, run_volatility_study)


def sample_inputs():
    rng = np.random.default_rng(620)
    dates = pd.period_range("1990-01", periods=240, freq="M")
    variance = pd.DataFrame(np.exp(rng.normal(-9, 0.8, (240, 6))), index=dates, columns=FACTORS)
    values = rng.normal(0.004, 0.04, (240, 6))
    return pd.DataFrame(values, index=dates, columns=FACTORS), variance


class FactorSourceTests(unittest.TestCase):
    def archive(self, text):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr("factor.csv", text)
        return stream.getvalue()

    def test_monthly_section_and_units(self):
        payload = self.archive("notes\n,Mom\n196312,3\n196401,1.5\n196402,-2\n\n Annual Returns\n1964,99\n")
        data = parse_factor_archive(payload, ("Mom",), "monthly")
        self.assertEqual([str(d) for d in data.index], ["1964-01", "1964-02"])
        np.testing.assert_allclose(data['Mom'], [0.015, -0.02])

    def test_daily_selection_and_invalid_values(self):
        payload = self.archive("notes\n,Mom\n19640102,1\n19640103,2\n19640203,3\n")
        data = parse_factor_archive(payload, ("Mom",), "daily", end="1964-01")
        self.assertEqual(len(data), 2)
        for row in ("19640102,-99.99", "19640102,nan", "19640102,inf"):
            with self.assertRaises(ValueError):
                parse_factor_archive(self.archive("notes\n,Mom\n" + row), ("Mom",), "daily")
        with self.assertRaises(ValueError):
            parse_factor_archive(self.archive("notes\n,Mom\n19640102,1\n19640102,2"), ("Mom",), "daily")

    def test_calendar_variance_is_prior_month_not_21_day_roll(self):
        index = pd.bdate_range("2020-01-01", "2020-03-31")
        daily = pd.DataFrame(np.tile(np.arange(len(index))[:, None] / 1000, (1, 6)), index=index, columns=FACTORS)
        monthly = pd.DataFrame(0.01, index=pd.period_range("2020-01", "2020-03", freq="M"), columns=FACTORS)
        variance, count = monthly_inputs(daily, monthly)
        self.assertAlmostEqual(variance.iloc[0, 0], daily.loc['2020-01', 'Mom'].var(ddof=1))
        self.assertEqual(count.tolist(), [23, 20, 22])
        with self.assertRaisesRegex(ValueError, "missing month"):
            monthly_inputs(daily, monthly.drop(monthly.index[1]))
        with self.assertRaisesRegex(ValueError, "fewer than 15"):
            monthly_inputs(daily.iloc[15:], monthly)


class VolatilityStudyTests(unittest.TestCase):
    def setUp(self):
        self.monthly, self.variance = sample_inputs()
        self.config = VolatilityConfig(holdout_month="2003-01", bootstrap_repeats=99)

    def test_grid_is_fixed_and_calibration_risk_matching_precedes_caps(self):
        dates, train, weights, constants = calibrated_weights(self.monthly, self.variance, self.config)
        self.assertEqual(len(overlay_specs()), 36)
        for name, spec in overlay_specs().items():
            if spec['cap']:
                self.assertLessEqual(max(weights[name]), 2)
            else:
                r = self.monthly[spec['factor']].iloc[2:].to_numpy()[train]
                self.assertAlmostEqual((r * weights[name][train]).std(ddof=1), r.std(ddof=1), places=12)
        self.assertTrue(all(value > 0 for value in constants.values()))

    def test_holdout_cannot_change_constants_or_prior_weights(self):
        original = calibrated_weights(self.monthly, self.variance, self.config)
        changed_r, changed_v = self.monthly.copy(), self.variance.copy()
        changed_r.loc['2003-01':] *= 4
        changed_v.loc['2003-01':] *= 9
        changed = calibrated_weights(changed_r, changed_v, self.config)
        self.assertEqual(original[3], changed[3])
        dates, train = original[:2]
        for name, spec in overlay_specs().items():
            end = int(train.sum()) + spec['lag_months']
            np.testing.assert_array_equal(original[2][name][:end], changed[2][name][:end])

    def test_truncation_does_not_change_fitted_scale_or_weights(self):
        original = calibrated_weights(self.monthly, self.variance, self.config)
        short = calibrated_weights(self.monthly.iloc[:-20], self.variance.iloc[:-20], self.config)
        self.assertEqual(original[3], short[3])
        for name in original[2]:
            np.testing.assert_array_equal(original[2][name][:-20], short[2][name])

    def test_hand_calculated_exposure_fee_proxy_and_financing(self):
        gross, net, turnover, finance = overlay_return_series([0.1, -0.02, 0.03], [1, 2, 0.5], 10, 120)
        np.testing.assert_allclose(turnover, [1, 1, 2])
        np.testing.assert_allclose(finance, [0, 0.001, 0])
        np.testing.assert_allclose(gross, [0.1, -0.04, 0.015])
        np.testing.assert_allclose(net, [0.099, -0.042, 0.013])

    def test_bad_inputs_and_short_histories_are_not_repaired(self):
        bad = self.variance.copy()
        bad.iloc[0, 0] = 0
        with self.assertRaises(ValueError):
            calibrated_weights(self.monthly, bad, self.config)
        with self.assertRaises(ValueError):
            calibrated_weights(self.monthly.iloc[:170], self.variance.iloc[:170], self.config)
        for value in (float('nan'), -1, 101):
            with self.assertRaises(ValueError):
                dataclasses.replace(self.config, overlay_cost_bps=value).validate()

    def test_complete_report_has_all_comparisons_and_no_investable_nav_claim(self):
        with patch('digalpha.network.request_bytes', side_effect=AssertionError('offline study')):
            record = run_volatility_study(self.monthly, self.variance, self.config)
        self.assertEqual(len(record['comparisons']), 36)
        self.assertEqual(len(record['holdout_trace']['months']), 84)
        self.assertEqual(record['primary_comparison'], 'Mkt-RF_inverse_variance_cap2_lag2')
        self.assertNotIn('annual_return', record['reference']['Mom']['gross'])
        self.assertIn('36', render_report(record))
        self.assertEqual(record['inference']['sharpe']['family_size'], 36)
        self.assertTrue(all(value['status'] == 'retained_exploratory_not_validated' for value in record['comparisons'].values()))

    def test_positive_and_null_paired_sharpe_controls(self):
        rng = np.random.default_rng(812)
        baseline = rng.normal(0, 0.01, (240, 4))
        managed = baseline.copy()
        managed[:, 2] += 0.02
        result = paired_sharpe_intervals(managed, baseline, repeats=199)
        self.assertGreater(result['bands'][2]['simultaneous_low_95'], 0)
        for j in (0, 1, 3):
            self.assertEqual(result['bands'][j]['difference'], 0)
            self.assertLessEqual(result['bands'][j]['simultaneous_low_95'], 0)
        with self.assertRaisesRegex(ValueError, 'Degenerate'):
            paired_sharpe_intervals(np.ones((120, 2)), np.ones((120, 2)), repeats=99)

    def test_related_market_history_detected_across_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            store = BoundedStore(Path(directory))
            first = register_study_plan(store, {}, {'a': {}}, {'url': 'https://mba.tuck.dartmouth.edu/industry'}, '2018-01-01', '2025-12-31')
            second = register_study_plan(store, {}, {'b': {}}, {'source_scope': 'another', 'research_domain': 'us_equity'}, '2020-01-01', '2026-01-31')
            self.assertEqual(second['prior_overlapping_holdout_plans'], [])
            self.assertEqual(second['prior_related_market_holdout_plans'], [first['plan_id']])
            third = register_study_plan(store, {}, {'b': {}}, {'source_scope': 'another', 'research_domain': 'us_equity'}, '2020-01-01', '2026-01-31')
            self.assertEqual(third['prior_overlapping_holdout_plans'], [second['plan_id']])

    def test_offline_trace_replay_detects_inconsistent_series_and_summaries(self):
        record = run_volatility_study(self.monthly, self.variance, self.config)
        with patch('digalpha.network.request_bytes', side_effect=AssertionError('no redownload')):
            result = verify_volatility_record(record, repeats=99)
        self.assertEqual(result['metric_groups_verified'], 228)
        self.assertFalse(result['is_new_market_validation'])
        self.assertEqual(set(result['block_sensitivity']), {'1', '3', '6'})
        bad = copy.deepcopy(record)
        name = next(iter(bad['comparisons']))
        bad['comparisons'][name]['holdout_gross']['excess_sharpe'] += 1
        with self.assertRaisesRegex(ValueError, 'Metric mismatch'):
            verify_volatility_record(bad, repeats=99)
        bad = copy.deepcopy(record)
        bad['holdout_trace']['adjusted_factor_returns'][name][0] += 0.1
        with self.assertRaises(ValueError):
            verify_volatility_record(bad, repeats=99)
        with self.assertRaises(ValueError):
            verify_volatility_record([], repeats=99)


if __name__ == '__main__':
    unittest.main()
