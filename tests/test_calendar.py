import copy
import dataclasses
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from digalpha.beta_study import fetch_industry_research_inputs
from digalpha.calendar_signals import calendar_signals, calendar_specs, centered_ranks, rank_weights, residual_scores
from digalpha.calendar_study import CalendarStudyConfig, calendar_protocol, prepare_calendar_targets, run_calendar_study
from digalpha.data import synthetic_panel
from digalpha.factors import catalog
from digalpha.library import build_library
from digalpha.performance import benchmark_calendar_regression
from digalpha.report import render_report, save_report
from digalpha.storage import BoundedStore


def fixture(days=2100, assets=12):
    panel = synthetic_panel(days, assets, seed=46)
    rng = np.random.default_rng(78)
    factors = pd.DataFrame(rng.normal(0, 0.008, (days, 4)), index=panel.close.index, columns=['Mkt-RF', 'SMB', 'HML', 'RF'])
    factors['RF'] = 0.0001
    return panel, factors


class CalendarSignalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel, cls.factors = fixture(756)
        cls.scores, cls.audit = calendar_signals(cls.panel, cls.factors)

    def test_month_formula_against_independent_scalar_oracle(self):
        month = pd.Period('2021-02', freq='M')
        mask = self.panel.close.index.to_period('M') == month
        r = self.panel.returns.loc[mask].iloc[:, 0].to_numpy()
        self.assertAlmostEqual(self.scores['max1'].loc[month].iloc[0], -max(r))
        self.assertAlmostEqual(self.scores['max5'].loc[month].iloc[0], -np.mean(sorted(r)[-5:]))
        self.assertAlmostEqual(self.scores['total_vol'].loc[month].iloc[0], -np.std(r, ddof=1))
        x = np.c_[np.ones(len(r)), self.factors.loc[mask, ['Mkt-RF', 'SMB', 'HML']]]
        y = r - self.factors.loc[mask, 'RF'].to_numpy()
        # Explicit normal equations form an independent oracle on this well-conditioned fixture.
        residual = y - x @ np.linalg.solve(x.T @ x, x.T @ y)
        self.assertAlmostEqual(self.scores['ivol_ff3'].loc[month].iloc[0], -residual.std(ddof=1), places=13)

    def test_calendar_momentum_not_252_session_proxy(self):
        monthly = self.panel.close.groupby(self.panel.close.index.to_period('M')).last()
        m = pd.Period('2021-06', freq='M')
        expected = monthly.loc[m - 1] / monthly.loc[m - 12] - 1
        np.testing.assert_allclose(self.scores['momentum_12_2'].loc[m], expected)

    def test_first_and_unconfirmed_last_month_excluded(self):
        index = self.scores['max1'].index
        self.assertNotIn(self.panel.close.index[0].to_period('M'), index)
        self.assertNotIn(self.panel.close.index[-1].to_period('M'), index)

    def test_future_prices_and_factor_revisions_do_not_change_past_signals(self):
        panel = dataclasses.replace(self.panel, close=self.panel.close.copy())
        factors = self.factors.copy()
        future = panel.close.index >= '2021-07-01'
        panel.close.loc[future] *= np.linspace(1, 4, future.sum())[:, None]
        factors.loc[future, ['Mkt-RF', 'SMB', 'HML']] *= 20
        changed, _ = calendar_signals(panel, factors)
        for name in self.scores:
            pd.testing.assert_frame_equal(self.scores[name].loc[:'2021-06'], changed[name].loc[:'2021-06'])

    def test_missing_returns_share_no_forward_fill_and_use_asset_mask(self):
        panel = dataclasses.replace(self.panel, close=self.panel.close.copy())
        panel.close.loc['2021-02-05', panel.close.columns[0]] = np.nan
        changed, _ = calendar_signals(panel, self.factors)
        month = pd.Period('2021-02', freq='M')
        mask = panel.close.index.to_period('M') == month
        ret = panel.returns.loc[mask].iloc[:, 0]
        self.assertEqual(ret.isna().sum(), 2)
        x = np.c_[np.ones(mask.sum()), self.factors.loc[mask, ['Mkt-RF', 'SMB', 'HML']]]
        finite = ret.notna().to_numpy()
        y = ret.to_numpy()[finite] - self.factors.loc[mask, 'RF'].to_numpy()[finite]
        beta = np.linalg.solve(x[finite].T @ x[finite], x[finite].T @ y)
        expected = -(y - x[finite] @ beta).std(ddof=1)
        self.assertAlmostEqual(changed['ivol_ff3'].loc[month].iloc[0], expected, places=13)
        self.assertTrue(np.isnan(changed['max5_residual'].loc[month].iloc[0]))
        panel.close.loc['2021-02-01':'2021-02-15', panel.close.columns[0]] = np.nan
        changed, _ = calendar_signals(panel, self.factors)
        self.assertTrue(np.isnan(changed['max1'].loc[month].iloc[0]))

    def test_singular_factor_design_stays_missing(self):
        f = self.factors.copy(); f['SMB'] = f['Mkt-RF']
        changed, _ = calendar_signals(self.panel, f)
        self.assertTrue(changed['ivol_ff3'].isna().all().all())

    def test_perfect_ff3_fit_has_zero_volatility_without_noise_ranks(self):
        loading = np.linspace(0.5, 1.5, 12)
        returns = self.factors['RF'].to_numpy()[:, None] + self.factors['Mkt-RF'].to_numpy()[:, None] * loading
        close = pd.DataFrame(100 * np.cumprod(1 + returns, axis=0), index=self.panel.close.index, columns=self.panel.close.columns)
        scores, _ = calendar_signals(dataclasses.replace(self.panel, close=close), self.factors)
        np.testing.assert_array_equal(scores['ivol_ff3'].to_numpy(), 0)

    def test_batched_regression_benchmark_matches_scalar_and_bounds_work(self):
        result = benchmark_calendar_regression(assets=10, repeats=1)
        self.assertLess(result['maximum_numeric_difference'], 1e-12)
        self.assertFalse(result['raw_data_retained'])
        with self.assertRaises(ValueError):
            benchmark_calendar_regression(assets=301)

    def test_schema_calendar_and_full_month_gaps_rejected(self):
        with self.assertRaisesRegex(ValueError, 'FF3'):
            calendar_signals(self.panel, self.factors.assign(RMW=0))
        with self.assertRaisesRegex(ValueError, 'aligned'):
            calendar_signals(self.panel, self.factors.iloc[:-1])
        mask = self.panel.close.index.to_period('M') != pd.Period('2021-02', freq='M')
        fields = {f.name: getattr(self.panel, f.name).loc[mask] for f in dataclasses.fields(self.panel) if f.name not in {'provenance', 'native_returns'}}
        with self.assertRaisesRegex(ValueError, 'missing month'):
            calendar_signals(dataclasses.replace(self.panel, **fields), self.factors.loc[mask])

    def test_rank_residual_controls_and_tie_weights(self):
        rng = np.random.default_rng(18)
        y, a, b = rng.normal(size=(3, 20))
        residual = residual_scores(y, [a, b])
        for x in [np.ones(20), centered_ranks(a), centered_ranks(b)]:
            self.assertAlmostEqual(float(x @ residual), 0, places=12)
        weights = rank_weights(np.r_[np.ones(5), np.ones(5) * 2])
        np.testing.assert_allclose(weights, np.r_[np.full(5, -0.1), np.full(5, 0.1)])
        np.testing.assert_array_equal(rank_weights(np.ones(10)), np.zeros(10))
        with self.assertRaisesRegex(ValueError, '10 available'):
            rank_weights(np.arange(9))


class CalendarStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel, cls.factors = fixture()
        cls.config = CalendarStudyConfig(holdout_start='2025-01-01', bootstrap_repeats=99)
        cls.prepared = prepare_calendar_targets(cls.panel, cls.factors, cls.config)
        cls.record = run_calendar_study(cls.panel, cls.factors, cls.config)

    def test_purge_lag_and_fixed_candidate_family(self):
        entries, dev, hold, targets, scores, traces, _ = self.prepared
        self.assertEqual(len(calendar_specs()), 13)
        self.assertLess(self.panel.close.index[entries[dev[-1] + 1]], pd.Timestamp('2025-01-01'))
        self.assertGreaterEqual(self.panel.close.index[entries[hold[0]]], pd.Timestamp('2025-01-01'))
        for name, weights in targets.items():
            np.testing.assert_allclose(weights.sum(axis=1), 0, atol=1e-14)
            np.testing.assert_allclose(np.abs(weights).sum(axis=1), 1, atol=1e-14)
            lag = calendar_specs()[name]['formation_lag_months']
            for trace in traces[name]:
                self.assertEqual(pd.Period(trace['formation_month'], freq='M'), pd.Timestamp(trace['signal_date']).to_period('M') - lag)

    def test_saved_results_complete_and_finite(self):
        self.assertEqual(self.record['candidate_count'], 13)
        self.assertEqual(self.record['inference']['family_size'], 12)
        self.assertEqual(self.record['ic_inference']['family_size'], 13)
        self.assertFalse(self.record['failed_books'])
        json.dumps(self.record, allow_nan=False)
        self.assertNotIn('periods', self.record['development']['books']['max1_lag0'])
        for book in self.record['books'].values():
            self.assertEqual(len(book['rank_ic']['period_values']), len(book['periods']))
            self.assertAlmostEqual(np.mean(book['rank_ic']['period_values']), book['rank_ic']['mean_over_valid_periods'])

    def test_library_and_report_preserve_scoped_development_and_holdout(self):
        record = copy.deepcopy(self.record); record['data_kind'] = 'synthetic'
        html = render_report(record)
        self.assertIn('开发期对照', html)
        with tempfile.TemporaryDirectory() as directory:
            store = BoundedStore(Path(directory))
            save_report(store, record)
            library = build_library(store, catalog())
            self.assertEqual(library['namespace_counts']['synthetic.calendar_book'], 13)
            self.assertEqual(library['evidence_count'], 26)

    def test_universe_scope_separates_12_and_49_without_merging_results(self):
        a = copy.deepcopy(self.record); b = copy.deepcopy(self.record)
        for record, count in ((a, 12), (b, 49)):
            record['provenance'] = 'PUBLIC_US_INDUSTRY: isolated library fixture'
            record['universe']['portfolio_count'] = count
        self.assertIn('49 个美国行业组合', render_report(b))
        with tempfile.TemporaryDirectory() as directory:
            store = BoundedStore(Path(directory))
            save_report(store, a); save_report(store, b)
            library = build_library(store, catalog())
            self.assertEqual(library['namespace_counts']['industry.calendar_book'], 13)
            self.assertEqual(library['namespace_counts']['industry49.calendar_book'], 13)
            self.assertEqual(library['evidence_count'], 52)

    def test_protocol_freezes_primary_reference_and_universe(self):
        protocol = calendar_protocol(49)
        self.assertEqual(protocol['portfolio_count'], 49)
        self.assertEqual(protocol['primary_comparison'], self.record['primary_comparison'])
        self.assertEqual(protocol['reference'], self.record['reference'])
        self.assertEqual(protocol['development_selection'], 'none')

    def test_ff3_fetch_uses_own_file_and_returns_frame(self):
        metadata = {'url': 'https://example.test', 'sha256': 'a', 'download_bytes': 10}
        with patch('digalpha.beta_study.fetch_industry_panel', return_value=(self.panel, metadata)), \
             patch('digalpha.beta_study.request_bytes', return_value=b'fixture') as request, \
             patch('digalpha.beta_study.parse_factor_archive', return_value=self.factors) as parse:
            _, factors, identity = fetch_industry_research_inputs(factor_model='ff3')
            self.assertIn('F-F_Research_Data_Factors_daily_CSV.zip', request.call_args.args[0])
            self.assertEqual(parse.call_args.args[1], ('Mkt-RF', 'SMB', 'HML', 'RF'))
            self.assertEqual(identity['daily_factor_model'], 'ff3')
            pd.testing.assert_frame_equal(factors, self.factors)


if __name__ == '__main__':
    unittest.main()
