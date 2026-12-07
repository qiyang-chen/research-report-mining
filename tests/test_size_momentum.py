import copy
import io
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from digalpha.cli import catalog, main
from digalpha.library import build_library
from digalpha.library_cache import build_library_cached
from digalpha.library_benchmark import library_digest
from digalpha.report import render_report
from digalpha.replay import replay_report
from digalpha.size_momentum import BOOKS, run_size_momentum, size_paths, size_pairs, size_specs, size_protocol
from digalpha.size_momentum_data import INPUT_COLUMNS, SOURCE_COLUMNS, parse_size_momentum, fetch_size_momentum_inputs
from digalpha.size_momentum_replay import verify_size_momentum
from digalpha.storage import BoundedStore


def archive(text):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', zipfile.ZIP_DEFLATED) as zipped:
        zipped.writestr('fixture.csv', text)
    return stream.getvalue()


def monthly_fixture(months=672):
    rng = np.random.default_rng(483)
    index = pd.period_range('1964-01', periods=months, freq='M')
    a = rng.normal(0.008, 0.04, (months, 12))
    a[:, 11] = 0.002
    a[:, 8] = (a[:, 1]-a[:, 0]+a[:, 3]-a[:, 2])/2
    return pd.DataFrame(a, index=index, columns=INPUT_COLUMNS)


def source_text(months=2):
    rows = '\n'.join(m.strftime('%Y%m')+',1,2,3,4,5,9' for m in pd.period_range('1964-01', periods=months, freq='M'))
    header = ','+','.join(SOURCE_COLUMNS)
    return 'Preamble\nAverage Value Weighted Returns -- Monthly\n'+header+'\n'+rows+'\n\nAverage Equal Weighted Returns -- Monthly\n'+header+'\n'+rows+'\n\nAnnual Returns\n,ignored\n1964,99999\n'


class SizeDataTests(unittest.TestCase):
    def test_two_sections_exact_columns_percent_conversion_and_annual_exclusion(self):
        frame = parse_size_momentum(archive(source_text()))
        self.assertEqual(frame.shape, (2, 8))
        np.testing.assert_array_equal(frame.iloc[0], [.01, .03, .04, .09]*2)
        self.assertEqual(tuple(frame.columns), INPUT_COLUMNS[:8])
        with self.assertRaisesRegex(ValueError, 'column order'):
            parse_size_momentum(archive(source_text().replace('BIG HiPRIOR', 'WRONG')))

    def test_missing_section_month_duplicate_and_invalid_return_fail(self):
        for content in (source_text().replace('Average Equal Weighted Returns -- Monthly', 'No EW'),
                        source_text(3).replace('196402,1,2,3,4,5,9\n', ''),
                        source_text().replace('196402', '196401'),
                        source_text().replace(',1,2,3,4,5,9', ',-99.99,2,3,4,5,9'),
                        source_text().replace(',1,2,3,4,5,9', ',-100,2,3,4,5,9')):
            with self.subTest(content=content[:30]), self.assertRaises(ValueError):
                parse_size_momentum(archive(content))

    def test_three_bounded_monthly_requests_and_exact_cross_source_calendar(self):
        mom = archive(',Mom\n196401,2\n196402,3\n\n')
        market = archive(',Mkt-RF,SMB,HML,RF\n196401,1,2,3,0.1\n196402,1,2,3,0.1\n\n')
        with patch('digalpha.size_momentum_data.request_bytes', side_effect=[archive(source_text()), mom, market]) as request:
            frame, identity = fetch_size_momentum_inputs()
        self.assertEqual(frame.shape, (2, 12))
        self.assertFalse(identity['raw_data_retained'])
        self.assertEqual(request.call_count, 3)
        self.assertTrue(all(call.kwargs['max_bytes'] == 2*1024**2 and 'daily' not in call.args[0].lower() for call in request.call_args_list))
        with patch('digalpha.size_momentum_data.request_bytes', side_effect=[archive(source_text()), mom, archive(',Mkt-RF,SMB,HML,RF\n196401,1,2,3,0.1\n\n')]):
            with self.assertRaisesRegex(ValueError, 'calendars disagree'):
                fetch_size_momentum_inputs()


class SizeStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = monthly_fixture()
        cls.record = run_size_momentum(cls.frame, repeats=99)

    def test_fixed_family_primary_and_hand_calculated_legs_and_rf_cancellation(self):
        self.assertEqual(len(size_specs()), 6)
        self.assertEqual(len(size_pairs()), 7)
        self.assertEqual(size_protocol()['primary_comparison'], ['vw_big', 'vw_balanced'])
        frame = self.frame.iloc[:1].copy()
        frame.iloc[0, :8] = [.01, .03, .04, .09, .02, .06, .05, .07]
        paths = size_paths(frame)
        self.assertAlmostEqual(paths['vw_small']['gross'][0], .02)
        self.assertAlmostEqual(paths['vw_big']['gross'][0], .05)
        self.assertAlmostEqual(paths['vw_balanced']['gross'][0], .035)
        for p in paths.values():
            np.testing.assert_allclose(p['winner_excess']+p['negative_loser_excess'], p['gross'], atol=1e-15)
        changed = frame.copy(); changed['RF'] += .01
        for name, p in size_paths(changed).items():
            np.testing.assert_array_equal(p['gross'], paths[name]['gross'])

    def test_future_values_and_prefix_do_not_change_past_spreads(self):
        prefix = size_paths(self.frame.iloc[:650])
        full = size_paths(self.frame)
        changed = self.frame.copy(); changed.iloc[650:, :8] += .2
        future = size_paths(changed)
        for name in BOOKS:
            for key in full[name]:
                np.testing.assert_array_equal(prefix[name][key], full[name][key][:650])
                np.testing.assert_array_equal(future[name][key][:650], full[name][key][:650])

    def test_cost_and_contribution_identity_and_all_periods_are_retained(self):
        record = self.record
        self.assertEqual({p: r['months'] for p, r in record['phases'].items()}, {'historical': 600, 'bridge': 36, 'evaluation': 36})
        for book in record['books'].values():
            mean = book['gross']['annualized_mean_excess_return']
            self.assertAlmostEqual(book['annualized_winner_excess_contribution']+book['annualized_negative_loser_excess_contribution'], mean)
            self.assertAlmostEqual(book['cost_proxy_adjusted']['annualized_mean_excess_return'], mean-.01)
            self.assertAlmostEqual(book['cost_scenarios']['stress']['annualized_mean_excess_return'], mean-.03)
            self.assertAlmostEqual(book['break_even_annual_total_drag_bps'], mean*10000)
        self.assertEqual({v['family_size'] for v in record['block_sensitivity'].values()}, {7})
        for book in record['books'].values():
            self.assertFalse({'nav', 'cagr', 'annual_return'} & set(book['gross']))

    def test_identity_precision_bound_missing_calendar_and_settings_reject(self):
        bad = self.frame.copy(); bad['Mom'] += .001
        with self.assertRaisesRegex(ValueError, 'precision'):
            run_size_momentum(bad, repeats=99)
        with self.assertRaises(ValueError):
            run_size_momentum(self.frame.drop(self.frame.index[25]), repeats=99)
        with self.assertRaises(ValueError):
            run_size_momentum(self.frame, repeats=True)

    def test_scalar_replay_and_tamper_detection_cover_paths_costs_regressions_intervals(self):
        result = verify_size_momentum(self.record)
        self.assertEqual(result['evaluation_monthly_book_rows_checked'], 216)
        self.assertEqual(result['paired_intervals_verified'], 21)
        edits = [lambda r: r['books']['vw_big']['monthly']['gross'].__setitem__(0, 9),
                 lambda r: r['books']['ew_small']['cost_scenarios']['stress'].__setitem__('excess_sharpe', 9),
                 lambda r: r['books']['vw_small']['market_size_regression_gross'].__setitem__('annualized_intercept', 9),
                 lambda r: r['block_sensitivity']['6']['comparisons'][0]['paired_sharpe_difference'].__setitem__('difference', 9),
                 lambda r: r['phases']['historical']['books']['vw_big'].__setitem__('annualized_winner_excess_contribution', 9)]
        for edit in edits:
            bad = copy.deepcopy(self.record); edit(bad)
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                verify_size_momentum(bad)

    def test_cli_preregisters_before_evaluation_replay_library_projection_and_html(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = BoundedStore(Path(tmp))
            def evaluate(frame, **kwargs):
                self.assertEqual(len(list(store.root.glob('plan-*.json'))), 1)
                record = copy.deepcopy(self.record); record['data_kind'] = 'synthetic'
                return record
            with patch('digalpha.cli.fetch_size_momentum_inputs', return_value=(self.frame, {'source_scope': 'synthetic_fixture'})), patch('digalpha.cli.run_size_momentum', side_effect=evaluate), redirect_stdout(io.StringIO()):
                self.assertEqual(main(['--store', tmp, 'size-momentum', '--bootstrap-repeats', '99']), 0)
            report = next(store.root.glob('run-*.json'))
            result = replay_report(report)
            self.assertEqual(result['kind'], 'offline_size_momentum_replay')
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(['--store', tmp, 'verify-study', str(report)]), 0)
            full, cached = build_library(store, catalog()), build_library_cached(store, catalog())
            self.assertEqual(library_digest(full), library_digest(cached))
            self.assertEqual(full['namespace_counts']['synthetic.size_momentum'], 6)
            self.assertNotIn('published_momentum.size_conditioned', full['namespace_counts'])
            self.assertEqual(full['unresolved_plans'], [])
            page = render_report(self.record)
            self.assertIn('年化 100 bps', page)
            self.assertIn('vw_big vs vw_balanced', page)


if __name__ == '__main__':
    unittest.main()
