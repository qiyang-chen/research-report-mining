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
from digalpha.hedge_controls import run_hedge_controls
from digalpha.inference_comparison import comparison_protocol, run_inference_comparison
from digalpha.library import build_library
from digalpha.library_cache import build_library_cached, project_record
from digalpha.library_benchmark import library_digest
from digalpha.library_view import render_library
from digalpha.report import save_report, render_report
from digalpha.report_refs import read_report_reference
from digalpha.replay import replay_report
from digalpha.size_momentum import run_size_momentum
from digalpha.size_momentum_data import INPUT_COLUMNS
from digalpha.storage import BoundedStore
from digalpha.study_inputs import load_size_input_report
from digalpha.study_inference import prepare_study_inference, run_study_inference, book_diagnostics
from digalpha.study_inference_replay import verify_study_inference


class StudyInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(); cls.store = BoundedStore(Path(cls.temp.name))
        a = np.random.default_rng(915).normal(.006, .04, (696, 12)); a[:, 11] = .002
        a[:, 8] = .5*(a[:, 1]-a[:, 0]+a[:, 3]-a[:, 2])
        frame = pd.DataFrame(a, index=pd.period_range('1964-01', periods=696, freq='M'), columns=INPUT_COLUMNS)
        base = run_size_momentum(frame, repeats=99); base['data_kind'] = 'synthetic'
        source = Path(save_report(cls.store, base)['json'])
        _, ref, _, _ = load_size_input_report(source)
        study = run_hedge_controls(frame, repeats=99)
        study.update(input_reference=ref, derived_input_sha256=ref['derived_input_sha256'], data_kind='synthetic')
        cls.source = Path(save_report(cls.store, study)['json'])
        p = comparison_protocol(10, 99, 1133)
        protocol_path = save_report(cls.store, {'kind': 'sharpe_inference_comparison_protocol', 'data_kind': 'synthetic', 'protocol': p})['json']
        context = run_inference_comparison(p)
        context['protocol_reference'] = read_report_reference(protocol_path, 'sharpe_inference_comparison_protocol')[1]
        cls.context = Path(save_report(cls.store, context)['json'])
        cls.prepared = prepare_study_inference(cls.source, cls.context)
        cls.baseline_evidence = build_library(cls.store, catalog())['evidence_count']
        cls.record = run_study_inference(cls.prepared)
        protocol_path = save_report(cls.store, {'kind': 'study_inference_sensitivity_protocol',
            **{k: cls.prepared[k] for k in ('protocol', 'source_reference', 'calibration_reference')}})['json']
        cls.record['protocol_reference'] = read_report_reference(protocol_path, 'study_inference_sensitivity_protocol')[1]
        cls.path = Path(save_report(cls.store, cls.record)['json'])

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_fixed_family_source_intervals_exact_and_no_copied_paths(self):
        self.assertEqual(len(self.record['inference']), 5)
        self.assertTrue(all(len(v['bands']) == 15 for v in self.record['inference'].values()))
        self.assertEqual(self.record['protocol']['bootstrap_repeats'], 99)
        self.assertEqual(self.record['evaluation_months'], 60)
        self.assertFalse(self.record['is_new_market_validation'])
        self.assertNotIn('monthly', json.dumps(self.record['inference']))
        self.assertNotIn('input_trace', self.record)
        self.assertNotIn('books', self.record)

    def test_arithmetic_sum_variance_matches_direct_covariances_and_scale_invariance(self):
        x = np.random.default_rng(83).normal(.002, .04, (60, 2))
        x[1:] += .5*x[:-1]
        result = book_diagnostics(x, ['a', 'b'])
        for j, name in enumerate(('a', 'b')):
            y = x[:, j]-x[:, j].mean()
            covariance = [sum(y[t]*y[t-k] for t in range(k, 60))/59 for k in range(12)]
            expected = 12*covariance[0]+2*sum((12-k)*covariance[k] for k in range(1, 12))
            self.assertAlmostEqual(result[name]['arithmetic_12month_sum_variance'], expected)
        changed = book_diagnostics(3*x, ['a', 'b'])
        self.assertAlmostEqual(result['a']['arithmetic_12month_sum_sharpe'], changed['a']['arithmetic_12month_sum_sharpe'])

    def test_independent_replay_all_intervals_and_diagnostic_groups(self):
        result = replay_report(self.path)
        self.assertEqual(result['paired_intervals_verified'], 75)
        self.assertEqual(result['metric_groups_verified'], 32)
        self.assertEqual(result['original_intervals_reproduced'], 15)
        self.assertEqual(result['source_monthly_book_rows_checked'], 720)

    def test_rejects_changed_method_protocol_interval_time_aggregation_and_reference(self):
        edits = [lambda r: r['protocol']['methods']['studentized_b12_l6'].__setitem__('hac_lags', 8),
            lambda r: r['inference']['studentized_b12_l6']['bands'][0].__setitem__('difference', 99),
            lambda r: r['book_diagnostics']['balanced.unhedged'].__setitem__('arithmetic_12month_sum_sharpe', 99),
            lambda r: r['source_reference'].__setitem__('sha256', '0'*64)]
        for edit in edits:
            bad = copy.deepcopy(self.record); edit(bad)
            with self.assertRaises(ValueError):
                verify_study_inference(bad, self.store.root)
        prepared = copy.deepcopy(self.prepared); prepared['protocol']['primary_method'] = 'legacy_b3'
        with self.assertRaises(ValueError):
            run_study_inference(prepared)

    def test_library_links_audit_to_source_without_new_factor_evidence(self):
        full = build_library(self.store, catalog()); cached = build_library_cached(self.store, catalog())
        self.assertEqual(library_digest(full), library_digest(cached))
        self.assertEqual(full['evidence_count'], self.baseline_evidence)
        self.assertEqual(len(full['inference_applications']), 1)
        self.assertEqual(full['runs'][self.source.stem]['inference_audit_run_ids'], [self.path.stem])
        projection = project_record(self.record)
        self.assertNotIn('inference', projection); self.assertNotIn('book_diagnostics', projection)
        self.assertIn('推断敏感性核对', render_library(full))
        self.assertIn('全部对照的逐项联合区间', render_report(self.record))

    def test_cli_protocol_precedes_computation_and_remains_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path in self.store.root.glob('run-*.json'):
                (root/path.name).write_bytes(path.read_bytes())
            def run(prepared):
                protocols = [json.loads(p.read_text(encoding='utf-8')) for p in root.glob('run-*.json')]
                self.assertGreaterEqual(sum(p['kind'] == 'study_inference_sensitivity_protocol' for p in protocols), 2)
                return copy.deepcopy(self.record)
            args = ['--store', tmp, 'study-inference', str(root/self.source.name), '--calibration', str(root/self.context.name)]
            with patch('digalpha.cli.run_study_inference', side_effect=run), patch('digalpha.network.request_bytes', side_effect=AssertionError('No HTTP')), redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
                self.assertEqual(main(args), 0)
            path = Path(json.loads(out.getvalue())['json'])
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(main(['--store', tmp, 'verify-study', str(path)]), 0)
            self.assertFalse((root/'llm_usage.json').exists())
            with patch('digalpha.cli.run_study_inference', side_effect=ValueError('controlled error')), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(main(args), 2)
            failures = [json.loads(p.read_text(encoding='utf-8')) for p in root.glob('run-*.json')]
            self.assertTrue(any(r['kind'] == 'study_inference_audit_failure' and r['protocol_reference'] for r in failures))


if __name__ == '__main__':
    unittest.main()
