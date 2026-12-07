import copy
import hashlib
import io
import json
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from digalpha.cli import main
from digalpha.factors import catalog
from digalpha.inference_comparison import comparison_protocol, run_inference_comparison, paired_coverage_counts
from digalpha.inference_comparison_replay import verify_inference_comparison
from digalpha.library import build_library
from digalpha.library_cache import build_library_cached, project_record
from digalpha.library_benchmark import library_digest
from digalpha.library_view import render_library
from digalpha.report import save_report, render_report
from digalpha.replay import replay_report
from digalpha.storage import BoundedStore


class InferenceComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.store = BoundedStore(Path(cls.temp.name))
        cls.protocol = comparison_protocol(10, 99, 1938)
        saved = save_report(cls.store, {'kind': 'sharpe_inference_comparison_protocol', 'data_kind': 'synthetic', 'protocol': cls.protocol})
        source = Path(saved['json']); payload = source.read_bytes()
        cls.record = run_inference_comparison(cls.protocol)
        cls.record['protocol_reference'] = {'file': source.name, 'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}
        cls.path = Path(save_report(cls.store, cls.record)['json'])

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_full_method_grid_new_seed_and_explicit_primary(self):
        self.assertEqual(comparison_protocol()['seed'], 48271)
        self.assertEqual(self.protocol['primary_method'], 'studentized_b12_l6')
        self.assertEqual(self.protocol['legacy_reference'], 'legacy_b3')
        self.assertEqual(len(self.protocol['methods']), 5)
        for grid in self.record['trial_diagnostics'].values():
            self.assertEqual(set(grid), set(self.protocol['methods']))
            self.assertTrue(all(len(rows) == 10 for rows in grid.values()))
        self.assertNotIn('returns', self.record)

    def test_paired_coverage_cross_counts_hand_example(self):
        result = paired_coverage_counts([[1, 0], [1, 0], [0, 0], [0, 0]], [[1, 0], [0, 0], [1, 0], [0, 0]])
        self.assertEqual(result, {'both_covered': 1, 'primary_only_covered': 1, 'legacy_only_covered': 1, 'both_missed': 1, 'coverage_rate_difference': 0.})

    def test_replay_uses_independent_scalar_algorithms_and_all_aggregate_rows(self):
        result = replay_report(self.path)
        self.assertEqual(result['trial_rows_checked'], 200)
        self.assertEqual(result['frozen_bootstrap_spot_checks'], 40)
        self.assertEqual(result['metric_groups_verified'], 140)
        self.assertFalse(result['is_new_market_validation'])

    def test_replay_rejects_changed_protocol_trace_rates_and_paired_counts(self):
        changes = [lambda r: r['protocol']['methods']['studentized_b12_l6'].__setitem__('hac_lags', 8),
            lambda r: r['trial_diagnostics']['gaussian_iid'].pop('legacy_b3'),
            lambda r: r['trial_diagnostics']['gaussian_iid']['studentized_b12_l6'][0].__setitem__(1, 123),
            lambda r: r['paired_primary_vs_legacy']['gaussian_iid'].__setitem__('both_covered', 100),
            lambda r: r['protocol_reference'].__setitem__('file', '../bad.json')]
        for edit in changes:
            bad = copy.deepcopy(self.record); edit(bad)
            with self.assertRaises(ValueError):
                verify_inference_comparison(bad, self.store.root)

    def test_index_cache_full_parity_no_factor_evidence_and_method_labels(self):
        full = build_library(self.store, catalog())
        cached = build_library_cached(self.store, catalog())
        self.assertEqual(library_digest(full), library_digest(cached))
        self.assertEqual(full['evidence_count'], 0)
        self.assertEqual(len(full['inference_checks'][0]['coverage_grid']), 20)
        self.assertNotIn('trial_diagnostics', project_record(self.record))
        self.assertEqual(render_library(full).count('class="inference-cell"'), 20)
        self.assertIn('studentized_b12_l6', render_report(self.record))

    def test_cli_protocol_saved_before_computation_offline_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            def run(p, **kwargs):
                paths = list(Path(tmp).glob('run-*.json'))
                self.assertEqual(len(paths), 1)
                saved = json.loads(paths[0].read_text(encoding='utf-8'))
                self.assertEqual(saved['kind'], 'sharpe_inference_comparison_protocol')
                self.assertEqual(p, saved['protocol'])
                return copy.deepcopy(self.record)
            with patch('digalpha.cli.run_inference_comparison', side_effect=run), patch('digalpha.network.request_bytes', side_effect=AssertionError('No network')), redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()):
                self.assertEqual(main(['--store', tmp, 'compare-inference', '--trials', '10', '--bootstrap-repeats', '99', '--seed', '1938']), 0)
            path = json.loads(stdout.getvalue())['json']
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(main(['--store', tmp, 'verify-study', path]), 0)
            self.assertFalse((Path(tmp)/'llm_usage.json').exists())

    def test_failure_retains_protocol_and_modified_design_rejected(self):
        bad = copy.deepcopy(self.protocol); bad['primary_method'] = 'legacy_b3'
        with self.assertRaises(ValueError):
            run_inference_comparison(bad)
        with tempfile.TemporaryDirectory() as tmp, patch('digalpha.cli.run_inference_comparison', side_effect=ValueError('controlled error')), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(main(['--store', tmp, 'compare-inference', '--trials', '10', '--bootstrap-repeats', '99']), 2)
            self.assertEqual({json.loads(p.read_text(encoding='utf-8'))['kind'] for p in Path(tmp).glob('run-*.json')}, {'sharpe_inference_comparison_protocol', 'inference_comparison_failure'})


if __name__ == '__main__':
    unittest.main()
