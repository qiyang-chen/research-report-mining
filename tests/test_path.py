import copy
import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from digalpha.calendar_signals import rank_weights
from digalpha.data import synthetic_panel
from digalpha.factors import catalog
from digalpha.library import build_library
from digalpha.metrics import rank_ic_array
from digalpha.path_signals import conditional_weights, path_measures, path_specs
from digalpha.path_study import PathStudyConfig, prepare_path_targets, run_path_study
from digalpha.report import render_report, save_report
from digalpha.storage import BoundedStore


class PathMeasureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = synthetic_panel(756, 12, seed=99)
        cls.measures, cls.audit = path_measures(cls.panel)

    def test_annual_skip_window_and_scalar_counts(self):
        month = pd.Period('2021-06', freq='M')
        returns = self.panel.returns.loc['2020-06-01':'2021-05-31'].iloc[:, 0]
        monthly = self.panel.close.groupby(self.panel.close.index.to_period('M')).last()
        pret = monthly.loc['2021-05'].iloc[0] / monthly.loc['2020-05'].iloc[0] - 1
        self.assertAlmostEqual(self.measures['pret12'].loc[month].iloc[0], pret, places=13)
        expected = np.sign(pret) * ((returns < 0).sum() - (returns > 0).sum()) / returns.notna().sum()
        self.assertAlmostEqual(self.measures['id'].loc[month].iloc[0], expected)
        q = np.minimum(4, np.floor(5 * (returns.abs().rank(method='average') - 0.5) / len(returns)))
        expected_mag = -np.sign(pret) * np.mean(np.sign(returns) * (5 - q) / 15)
        self.assertAlmostEqual(self.measures['idmag'].loc[month].iloc[0], expected_mag)

    def test_equal_cumulative_returns_distinguish_continuous_and_discrete_paths(self):
        panel = dataclasses.replace(self.panel, close=self.panel.close.copy())
        returns = self.panel.returns.fillna(0).to_numpy(copy=True)
        window = (panel.close.index >= '2020-02-01') & (panel.close.index <= '2021-01-31')
        n = int(window.sum()); indices = np.flatnonzero(window)
        returns[window, 0] = 1.2 ** (1 / n) - 1
        returns[window, 1] = -0.001
        returns[indices[-1], 1] = 1.2 / 0.999 ** (n - 1) - 1
        returns[window, 2] = 0.8 ** (1 / n) - 1
        returns[window, 3] = 0.001
        returns[indices[-1], 3] = 0.8 / 1.001 ** (n - 1) - 1
        panel.close.iloc[:, :] = 100 * np.cumprod(1 + returns, axis=0)
        result, _ = path_measures(panel)
        np.testing.assert_allclose(result['pret12'].loc['2021-02'].iloc[:4], [0.2, 0.2, -0.2, -0.2], atol=1e-12)
        np.testing.assert_allclose(result['id'].loc['2021-02'].iloc[:4], [-1, (n - 2) / n, -1, (n - 2) / n])

    def test_zero_days_change_id_denominator_but_not_idz(self):
        panel = dataclasses.replace(self.panel, close=self.panel.close.copy())
        r = self.panel.returns.fillna(0).to_numpy(copy=True)
        window = (panel.close.index >= '2020-02-01') & (panel.close.index <= '2021-01-31')
        r[window, 0] = 0.001; r[np.flatnonzero(window)[::3], 0] = 0
        r[window, 1] = 0
        panel.close.iloc[:, :] = 100 * np.cumprod(1 + r, axis=0)
        result, _ = path_measures(panel)
        observed = panel.returns.loc['2020-02':'2021-01'].iloc[:, 0]
        self.assertAlmostEqual(result['id'].loc['2021-02'].iloc[0], -(observed > 0).mean())
        self.assertAlmostEqual(result['idz'].loc['2021-02'].iloc[0], -1)
        self.assertTrue(np.isnan(result['idz'].loc['2021-02'].iloc[1]))

    def test_skipped_month_and_future_changes_cannot_change_current_formation(self):
        panel = dataclasses.replace(self.panel, close=self.panel.close.copy())
        change = panel.close.index >= '2021-06-01'
        panel.close.loc[change] *= np.linspace(1.01, 5, change.sum())[:, None]
        new, _ = path_measures(panel)
        for name in new:
            pd.testing.assert_frame_equal(self.measures[name].loc[:'2021-06'], new[name].loc[:'2021-06'])

    def test_missing_observations_are_not_bridged_and_coverage_is_enforced(self):
        panel = dataclasses.replace(self.panel, close=self.panel.close.copy())
        panel.close.loc['2020-07-06', panel.close.columns[0]] = np.nan
        scores, _ = path_measures(panel)
        observed = panel.returns.loc['2020-06':'2021-05'].iloc[:, 0]
        self.assertEqual(observed.isna().sum(), 2)
        pret = scores['pret12'].loc['2021-06'].iloc[0]
        expected = np.sign(pret) * ((observed < 0).sum() - (observed > 0).sum()) / observed.notna().sum()
        self.assertAlmostEqual(scores['id'].loc['2021-06'].iloc[0], expected)
        panel.close.loc['2020-07':'2020-09', panel.close.columns[0]] = np.nan
        scores, _ = path_measures(panel)
        self.assertTrue(np.isnan(scores['id'].loc['2021-06'].iloc[0]))

    def test_whole_missing_month_and_short_source_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'annual formation'):
            path_measures(synthetic_panel(320, 12))
        mask = self.panel.close.index.to_period('M') != pd.Period('2020-08', freq='M')
        fields = {f.name: getattr(self.panel, f.name).loc[mask] for f in dataclasses.fields(self.panel) if f.name not in {'provenance', 'native_returns'}}
        with self.assertRaisesRegex(ValueError, 'missing month'):
            path_measures(dataclasses.replace(self.panel, **fields))


class PathPortfolioTests(unittest.TestCase):
    def test_quality_tilt_conditions_both_momentum_legs(self):
        pret = np.linspace(-0.3, 0.3, 12)
        quality = np.tile([-0.5, 0.1, 0.2, 0.4], 3)
        w = conditional_weights(pret, quality, 'tilt', np.ones(12, bool))
        self.assertTrue((w[:4] < 0).all()); self.assertTrue((w[-4:] > 0).all())
        self.assertGreater(abs(w[0]), abs(w[3])); self.assertGreater(w[8], w[11])
        self.assertAlmostEqual(w.sum(), 0); self.assertAlmostEqual(np.abs(w).sum(), 1)
        np.testing.assert_array_equal(w[4:8], 0)

    def test_equal_information_reduces_to_same_momentum_book(self):
        pret = np.arange(12, dtype=float)
        expected = conditional_weights(pret, np.zeros(12), 'equal', np.ones(12, bool))
        for method in ('continuous_half', 'discrete_half', 'tilt'):
            np.testing.assert_allclose(conditional_weights(pret, np.zeros(12), method, np.ones(12, bool)), expected)

    def test_quality_halves_are_opposite_and_momentum_ties_never_use_symbol_order(self):
        pret = np.arange(12, dtype=float)
        quality = np.tile([-0.5, 0.1, 0.2, 0.4], 3)
        left = conditional_weights(pret, quality, 'continuous_half', np.ones(12, bool))
        right = conditional_weights(pret, quality, 'discrete_half', np.ones(12, bool))
        self.assertFalse(((left != 0) & (right != 0)).any())
        self.assertEqual(np.count_nonzero(left), 4)
        for method in ('equal', 'continuous_half', 'discrete_half', 'tilt', 'rank'):
            np.testing.assert_array_equal(conditional_weights(np.ones(12), quality, method, np.ones(12, bool)), 0)

    def test_shape_completeness_and_unknown_rules_fail(self):
        with self.assertRaises(ValueError):
            conditional_weights(np.arange(12), np.arange(11), 'equal', np.ones(12, bool))
        with self.assertRaisesRegex(ValueError, 'ten complete'):
            conditional_weights(np.arange(12), np.arange(12), 'equal', np.arange(12) < 9)
        with self.assertRaisesRegex(ValueError, 'Unknown'):
            conditional_weights(np.arange(12), np.arange(12), 'winner', np.ones(12, bool))


class PathStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = synthetic_panel(2100, 49, seed=113)
        cls.rf = pd.Series(0.0001, index=cls.panel.close.index)
        cls.config = PathStudyConfig(holdout_start='2025-01-01', bootstrap_repeats=99)
        cls.prepared = prepare_path_targets(cls.panel, cls.config)
        cls.record = run_path_study(cls.panel, cls.rf, cls.config)

    def test_purge_common_universe_and_old_momentum_control(self):
        entries, dev, holdout, targets, traces, _, _ = self.prepared
        self.assertLess(self.panel.close.index[entries[dev[-1] + 1]], pd.Timestamp('2025-01-01'))
        self.assertGreaterEqual(self.panel.close.index[entries[holdout[0]]], pd.Timestamp('2025-01-01'))
        monthly = self.panel.close.groupby(self.panel.close.index.to_period('M')).last()
        for i, trace in enumerate(traces['momentum_11m_rank']):
            m = pd.Timestamp(trace['signal_date']).to_period('M')
            expected = rank_weights((monthly.loc[m - 1] / monthly.loc[m - 12] - 1).to_numpy())
            np.testing.assert_allclose(targets['momentum_11m_rank'][i], expected, atol=1e-14)
        for weights in targets.values():
            np.testing.assert_allclose(weights.sum(axis=1), 0, atol=1e-14)
            np.testing.assert_allclose(np.abs(weights).sum(axis=1), 1, atol=1e-14)

    def test_ic_excludes_signal_date_ineligible_assets_even_when_future_price_exists(self):
        panel = dataclasses.replace(self.panel, eligible=self.panel.eligible.copy())
        panel.eligible.iloc[:, 0] = False
        entries, _, holdout, targets, _, _, eligible = prepare_path_targets(panel, self.config)
        r = run_path_study(panel, self.rf, self.config)
        i = holdout[0]
        label = (panel.close.iloc[entries[i + 1]] / panel.close.iloc[entries[i]] - 1).to_numpy()
        self.assertTrue(np.isfinite(label[0])); self.assertFalse(eligible[i, 0])
        for name, book in r['books'].items():
            expected = rank_ic_array(targets[name][i, eligible[i]], label[eligible[i]])
            self.assertAlmostEqual(book['target_weight_rank_ic']['period_values'][0], expected)

    def test_all_predeclared_comparisons_scenarios_and_additive_attribution_survive(self):
        r = self.record
        self.assertEqual(r['candidate_count'], 8); self.assertEqual(r['inference']['family_size'], 8)
        self.assertEqual(len(r['comparisons']), 8); self.assertEqual(len(path_specs()), 8)
        self.assertEqual(r['study_protocol']['additional_predeclared_contrast'], ['fip_continuous_half', 'fip_discrete_half'])
        for name, book in r['books'].items():
            self.assertEqual(book['metrics'], r['cost_scenarios']['base'][name]['metrics'])
            a = book['annualized_mean_attribution']
            self.assertAlmostEqual(a['excess_return'], a['asset_pnl'] + a['cash_interest'] - a['risk_free_return'] - a['transaction_cost'] - a['stock_borrow_cost'] - a['financing_spread_cost'], places=11)
            free = r['cost_scenarios']['frictionless'][name]['annualized_mean_attribution']
            self.assertEqual(free['transaction_cost'] + free['stock_borrow_cost'] + free['financing_spread_cost'], 0)
        json.dumps(r, allow_nan=False)

    def test_report_and_library_keep_path_book_namespace(self):
        r = copy.deepcopy(self.record); r['data_kind'] = 'synthetic'
        html = render_report(r)
        self.assertIn('预设费用情景', html); self.assertIn('连续型与离散型对照', html)
        with tempfile.TemporaryDirectory() as directory:
            store = BoundedStore(Path(directory)); save_report(store, r)
            library = build_library(store, catalog())
            self.assertEqual(library['namespace_counts']['synthetic.path_book'], 8)
            self.assertEqual(library['evidence_count'], 16)


if __name__ == '__main__':
    unittest.main()
