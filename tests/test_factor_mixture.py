import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import pandas as pd

from digalpha.cli import main
from digalpha.factor_data import FACTORS, fetch_monthly_factors
from digalpha.factor_mixture import (MIX_FACTORS, mixture_pairs, mixture_paths, mixture_summary,
    prepare_mixture_weights, run_factor_mixture)
from digalpha.mixture_weights import inverse_volatility_weights, rolling_covariance, shrink_diagonal, simplex_minimum_variance
from digalpha.mixture_reference import benchmark_mixture_allocation, reference_mixture_weights
from digalpha.mixture_replay import verify_factor_mixture
from digalpha.report import render_report


def fixture():
    rng = np.random.default_rng(518)
    index = pd.period_range('1964-01', '2026-09', freq='M')
    values = rng.normal(.004, .03, (len(index), 6))
    values[:, 5] -= .5 * values[:, 2]
    return pd.DataFrame(values, index=index, columns=FACTORS)


class MixtureAllocationTests(unittest.TestCase):
    def test_window_and_information_cutoff_match_independent_covariance(self):
        rng = np.random.default_rng(12)
        a = rng.normal(0, .02, (200, 3))
        actual = rolling_covariance(a)
        self.assertTrue(np.isnan(actual[:61]).all())
        for t in (61, 62, 140, 199):
            np.testing.assert_allclose(actual[t], np.cov(a[t-61:t-1], rowvar=False, ddof=1), atol=1e-18)
        changed = a.copy(); changed[100:] *= 3
        np.testing.assert_array_equal(actual[:102], rolling_covariance(changed)[:102])
        np.testing.assert_array_equal(actual, rolling_covariance(np.asfortranarray(a)))

    def test_simplex_solution_satisfies_kkt_and_boundary_case(self):
        rng = np.random.default_rng(73)
        a = rng.normal(size=(40, 3, 3))
        c = a @ a.swapaxes(-1, -2) + np.eye(3)*.2
        w = simplex_minimum_variance(c)
        np.testing.assert_allclose(w.sum(axis=1), 1, atol=1e-14)
        self.assertTrue((w >= 0).all())
        for matrix, weight in zip(c, w):
            gradient = matrix @ weight
            active = weight > 1e-10
            level = weight @ gradient
            np.testing.assert_allclose(gradient[active], level, atol=1e-12)
            self.assertTrue((gradient[~active] >= level-1e-12).all())
        np.testing.assert_array_equal(simplex_minimum_variance([[1., 2.], [2., 9.]]), [1., 0.])

    def test_shrinkage_and_invalid_risk_do_not_use_a_floor(self):
        shrunk = shrink_diagonal(np.ones((3, 3)))
        np.testing.assert_array_equal(np.diag(shrunk), [1, 1, 1])
        np.testing.assert_allclose(simplex_minimum_variance(shrunk), np.ones(3)/3, atol=1e-14)
        for matrix in (np.zeros((3, 3)), [[1., 3.], [3., 1.]], [[1., 2.], [1., 4.]]):
            with self.assertRaises(ValueError):
                simplex_minimum_variance(matrix)
        with self.assertRaises(ValueError):
            inverse_volatility_weights(np.diag([1., 0.]))

    def test_bounded_batched_benchmark_matches_scalar(self):
        result = benchmark_mixture_allocation(240, 1)
        self.assertLess(result['maximum_weight_difference'], 1e-12)
        self.assertGreater(result['speedup'], 0)


class FactorMixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.monthly = fixture()
        cls.record = run_factor_mixture(cls.monthly, repeats=99)

    def test_fixed_family_phases_and_constraints(self):
        weights, masks, _ = prepare_mixture_weights(self.monthly)
        self.assertEqual([int(m.sum()) for m in masks], [312, 324, 117])
        self.assertEqual(len(weights), 10)
        self.assertEqual(len(mixture_pairs()), 13)
        for w in weights.values():
            self.assertTrue((w[masks[1] | masks[2]] >= 0).all())
            np.testing.assert_allclose(w[masks[1] | masks[2]].sum(axis=1), 1, atol=1e-14)
        self.assertIn('不是新增的个股 alpha', render_report(self.record))

    def test_frozen_weights_future_isolation_prefix_and_scalar_parity(self):
        original = prepare_mixture_weights(self.monthly)[0]
        changed = self.monthly.copy(); changed.loc['2000-01':] *= [2, -1, 4, .5, -2, 3]
        after = prepare_mixture_weights(changed)[0]
        cutoff = self.monthly.index.get_loc('2000-01')
        for name in original:
            stop = cutoff+2 if 'rolling' in name else len(self.monthly)
            np.testing.assert_array_equal(original[name][:stop], after[name][:stop])
        prefix = prepare_mixture_weights(self.monthly.iloc[:-12])[0]
        reference = reference_mixture_weights(self.monthly)
        for name in original:
            np.testing.assert_array_equal(original[name][:-12], prefix[name])
            np.testing.assert_allclose(original[name], reference[name], rtol=1e-11, atol=1e-13, equal_nan=True)

    def test_allocation_changes_charge_both_legs_and_liquidation(self):
        values = np.full((3, 3), .01)
        w = np.eye(3)
        gross, net, changes, trade, borrow, _ = mixture_paths(values, w)
        np.testing.assert_array_equal(changes, [2, 4, 6])
        np.testing.assert_allclose(net, gross-trade-borrow)
        np.testing.assert_allclose(borrow, np.full(3, .01/12))
        with self.assertRaises(ValueError):
            mixture_paths(values, w*2)

    def test_component_mean_and_variance_add_to_portfolio(self):
        for name, book in self.record['books'].items():
            net_mean = sum(book['annualized_mean_components'].values())-book['annualized_trade_proxy']-book['annualized_borrow_proxy']
            self.assertAlmostEqual(net_mean, book['cost_proxy_adjusted']['annualized_mean_excess_return'], places=13)
            self.assertAlmostEqual(sum(book['realized_variance_contribution'].values()), 1, places=12)
            if 'rolling' not in name:
                self.assertLess(book['ff5_momentum_spanning_gross']['maximum_absolute_residual'], 1e-12)

    def test_scalar_replay_and_tampering(self):
        result = verify_factor_mixture(self.record)
        self.assertEqual(result['metric_groups_verified'], 100)
        self.assertEqual(result['paired_intervals_verified'], 39)
        for mutate in (
            lambda r: r['books']['vm_equal']['monthly']['weights'][0].__setitem__(0, .8),
            lambda r: r['calibration_covariance'][0].__setitem__(0, 99),
            lambda r: r['books']['vm_equal']['annualized_mean_components'].__setitem__('HML', 99),
            lambda r: r['books']['vm_equal']['market_size_regression_gross'].__setitem__('annualized_intercept', 99),
            lambda r: r['historical_bridge']['books']['mom']['gross'].__setitem__('excess_sharpe', 99),
        ):
            changed = copy.deepcopy(self.record); mutate(changed)
            with self.assertRaises(ValueError):
                verify_factor_mixture(changed)

    def test_monthly_only_source_requests_and_calendar_mismatch(self):
        index = pd.period_range('1964-01', periods=2, freq='M')
        def parse(payload, columns, frequency, start, end):
            return pd.DataFrame(.01, index=index, columns=columns)
        with patch('digalpha.factor_data.request_bytes', return_value=b'data') as network, patch('digalpha.factor_data.parse_factor_archive', side_effect=parse):
            values, metadata = fetch_monthly_factors()
        self.assertEqual(network.call_count, 2)
        self.assertTrue(all('daily' not in call.args[0].lower() for call in network.call_args_list))
        self.assertFalse(metadata['daily_files_downloaded'])
        self.assertEqual(tuple(values.columns), FACTORS)
        def mismatch(payload, columns, frequency, start, end):
            return pd.DataFrame(.01, index=index[:1] if columns == ('Mom',) else index, columns=columns)
        with patch('digalpha.factor_data.request_bytes', return_value=b'data'), patch('digalpha.factor_data.parse_factor_archive', side_effect=mismatch), self.assertRaises(ValueError):
            fetch_monthly_factors()

    def test_cli_plan_and_offline_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch('digalpha.cli.fetch_monthly_factors', return_value=(self.monthly, {'source_scope': 'synthetic_mixture', 'research_domain': 'us_equity'})), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(['--store', directory, 'factor-mixture', '--bootstrap-repeats', '99']), 0)
            result = json.loads(output.getvalue())
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(['--store', directory, 'verify-study', result['json']]), 0)
            self.assertEqual(json.loads(output.getvalue())['paired_intervals_verified'], 39)


if __name__ == '__main__':
    unittest.main()
