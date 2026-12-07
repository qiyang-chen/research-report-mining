import copy
import io
import json
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from digalpha.cli import main
from digalpha.factors import catalog
from digalpha.library import build_library
from digalpha.library_benchmark import library_digest
from digalpha.library_cache import build_library_cached, project_record
from digalpha.replay import replay_report
from digalpha.report import render_report, save_report
from digalpha.seasonality_benchmark import benchmark_seasonality
from digalpha.seasonality_data import FACTOR_COLUMNS
from digalpha.seasonality_replay import verify_seasonality
from digalpha.seasonality_signals import NAMES, seasonal_targets
from digalpha.seasonality_study import METHODS, run_seasonality_study, seasonality_pairs, seasonality_protocol
from digalpha.storage import BoundedStore


def fixture():
    values = np.random.default_rng(781).normal(.005, .05, (687, 54))
    values[:, -2] = .0015
    return pd.DataFrame(values, index=pd.period_range('1969-07', periods=687, freq='M'),
                        columns=[f'I{i:02d}' for i in range(49)]+list(FACTOR_COLUMNS))


class SeasonalityStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = fixture()
        cls.record = run_seasonality_study(cls.frame, repeats=99)
        cls.record['data_kind'] = 'synthetic'

    def test_complete_fixed_family_and_bounded_artifacts(self):
        r = self.record
        self.assertEqual(tuple(r['books']), NAMES)
        self.assertEqual(len(seasonality_pairs()), 10)
        self.assertEqual(tuple(r['inference']), tuple(METHODS))
        self.assertTrue(all(len(v['bands']) == 10 for v in r['inference'].values()))
        self.assertEqual(len(r['evaluation_months']), 117)
        self.assertEqual(r['evaluation_months'][0], '2017-01')
        self.assertEqual(r['evaluation_months'][-1], '2026-09')
        for book in r['books'].values():
            self.assertEqual(set(book['cost_scenarios']), {'frictionless','base','stress'})
            self.assertTrue(all(len(v['periods']) == 117 for v in book['cost_scenarios'].values()))
        self.assertTrue(all(v['months'] == 324 for v in r['development'].values()))
        text = render_report(r)
        self.assertIn('全部十项对照与四种检验', text)
        self.assertNotIn('input_trace', text)
        with tempfile.TemporaryDirectory() as tmp:
            result = save_report(BoundedStore(Path(tmp)), r)
            self.assertLess(Path(result['json']).stat().st_size, 2*1024**2)
            self.assertLess(Path(result['html']).stat().st_size, 100_000)

    def test_protocol_is_detached_and_replay_rejects_changed_outputs(self):
        detached = seasonality_protocol(99)
        detached['inference_methods']['legacy_b3']['block_length'] = 5
        self.assertEqual(METHODS['legacy_b3']['block_length'], 3)
        changes = [
            lambda r: r['protocol'].__setitem__('primary_method', 'legacy_b3'),
            lambda r: r['input_trace']['values'][0].__setitem__(0, True),
            lambda r: r['input_trace']['values'][0].__setitem__(0, .99),
            lambda r: r['development'].__setitem__('unknown', {}),
            lambda r: r['books'][NAMES[0]]['cost_scenarios'].__setitem__('free_money', {}),
            lambda r: r['books'][NAMES[0]]['cost_scenarios']['base']['periods'][0].__setitem__('trade_cost_over_start_nav', .99),
            lambda r: r['inference']['legacy_b3']['bands'][0].__setitem__('difference', 99),
        ]
        for edit in changes:
            value = copy.deepcopy(self.record); edit(value)
            with self.subTest(edit=changes.index(edit)), self.assertRaises(ValueError):
                verify_seasonality(value)

    def test_development_is_unchanged_by_evaluation_returns(self):
        changed = self.frame.copy()
        changed.loc[changed.index >= '2017-01', changed.columns[:49]] *= 1.1
        actual = run_seasonality_study(changed, repeats=99)
        self.assertEqual(actual['development'], self.record['development'])
        self.assertNotEqual(actual['books'][NAMES[0]]['metrics'], self.record['books'][NAMES[0]]['metrics'])

    def test_development_bankruptcy_is_not_an_acceptable_completed_study(self):
        frame = self.frame.copy()
        pos, weights = seasonal_targets(frame.iloc[:,:49])
        t = frame.index.get_loc('1990-01')
        j = int(np.argmin(weights[NAMES[0]][np.flatnonzero(pos == t)[0]]))
        frame.iloc[t,j] = 100.0
        with self.assertRaisesRegex(ValueError, 'bankrupt'):
            run_seasonality_study(frame, repeats=99)

    def test_library_retains_all_books_without_caching_input_or_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = BoundedStore(Path(tmp)); save_report(store, self.record)
            full, cached = build_library(store, catalog()), build_library_cached(store, catalog())
            self.assertEqual(library_digest(full), library_digest(cached))
            self.assertEqual(full['evidence_count'], 16)
            self.assertEqual(full['namespace_counts']['synthetic.seasonality'], 8)
            self.assertEqual(full['outcome_counts'], {'synthetic_only': 16})
            projected = project_record(self.record)
            self.assertNotIn('input_trace', projected)
            self.assertNotIn('inference', projected)
            self.assertNotIn('cost_scenarios', projected['books'][NAMES[0]])
            self.assertLess(len(json.dumps(projected).encode()), 20_000)

    def test_cli_registers_first_full_offline_replay_and_failure_retention(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def run(frame, *, repeats):
                plans = list(root.glob('plan-*.json'))
                self.assertEqual(len(plans), 1)
                saved = json.loads(plans[0].read_text(encoding='utf-8'))
                self.assertEqual(saved['config'], seasonality_protocol(99))
                self.assertEqual(saved['data_identity']['input_sha256'], self.record['input_sha256'])
                return copy.deepcopy(self.record)
            identity = {'provider':'synthetic_fixture','source_scope':'synthetic_seasonality_test'}
            args = ['--store', tmp, 'seasonality-study', '--bootstrap-repeats', '99']
            with patch('digalpha.cli.fetch_seasonality_inputs', return_value=(self.frame, identity)), \
                 patch('digalpha.cli.run_seasonality_study', side_effect=run), \
                 patch('digalpha.network.request_bytes', side_effect=AssertionError('No network')), \
                 redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main(args), 0)
            path = Path(json.loads(out.getvalue())['json'])
            with patch('digalpha.network.request_bytes', side_effect=AssertionError('Offline replay')), \
                 redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main(['--store', tmp, 'verify-study', str(path)]), 0)
            result = json.loads(Path(json.loads(out.getvalue())['json']).read_text(encoding='utf-8'))
            self.assertEqual(result['paired_intervals_verified'], 40)
            self.assertEqual(result['metric_groups_verified'], 72)
            self.assertEqual(result['monthly_book_rows_verified'], 5400)
            self.assertEqual(result['target_rows_reconstructed'], 3576)
            with patch('digalpha.cli.fetch_seasonality_inputs', return_value=(self.frame, identity)), \
                 patch('digalpha.cli.run_seasonality_study', side_effect=ValueError('controlled failure')), \
                 redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(main(args), 2)
            library = build_library(BoundedStore(root), catalog())
            self.assertEqual(len(library['failed_attempts']), 1)
            self.assertFalse(library['unresolved_plans'])
            self.assertFalse((root/'llm_usage.json').exists())

    def test_full_family_performance_outputs_are_equivalent(self):
        result = benchmark_seasonality()
        self.assertLess(result['maximum_target_difference'], 1e-10)
        self.assertEqual(result['target_months'], 447)
        self.assertEqual(result['books'], 8)
        self.assertEqual(result['network_calls'], 0)
        self.assertTrue(all(v > 0 for v in result['seconds_median'].values()))
        self.assertTrue(all(v > 0 for v in result['tracemalloc_peak_bytes'].values()))


if __name__ == '__main__':
    unittest.main()
