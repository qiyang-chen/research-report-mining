import copy
import hashlib
import io
import json
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from digalpha.book_replay import same
from digalpha.cli import main
from digalpha.factors import catalog
from digalpha.library import build_library
from digalpha.library_cache import build_library_cached, project_record
from digalpha.library_benchmark import library_digest
from digalpha.library_view import render_library
from digalpha.report import save_report, render_report
from digalpha.replay import replay_report
from digalpha.sharpe_calibration import (SCENARIOS, EVENTS, _ar_path, _events, _summarize,
    calibration_protocol, simulation_streams, simulate_pair, run_sharpe_calibration)
from digalpha.sharpe_calibration_replay import verify_sharpe_calibration
from digalpha.storage import BoundedStore


class SharpeCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.store = BoundedStore(Path(cls.temporary.name))
        cls.protocol = calibration_protocol(10, 99)
        saved = save_report(cls.store, {'kind': 'sharpe_interval_calibration_protocol', 'data_kind': 'synthetic', 'protocol': cls.protocol})
        path = Path(saved['json']); payload = path.read_bytes()
        cls.record = run_sharpe_calibration(cls.protocol)
        cls.record['protocol_reference'] = {'file': path.name, 'sha256': hashlib.sha256(payload).hexdigest(), 'bytes': len(payload)}
        cls.path = Path(save_report(cls.store, cls.record)['json'])

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_ar_recursion_hand_calculation_and_unit_variance_scale(self):
        got = _ar_path(np.array([[1., 2.], [3., -1.]]), .6, np.array([0., 1.]))
        np.testing.assert_allclose(got, [[.8, 2.2], [2.88, .52]], rtol=0, atol=1e-14)

    def test_dgp_population_moments_dependence_and_known_injection(self):
        for index, scenario in enumerate(SCENARIOS):
            a, b, alt = simulate_pair(scenario, np.random.default_rng(461+index), months=40000, contrasts=3)
            sigma = np.array([.02, .04, .06])
            # Fixed long simulation checks the analytic normalization, not investment efficacy.
            np.testing.assert_allclose(a.std(axis=0), sigma, rtol=.12, atol=0)
            self.assertAlmostEqual(b[:, 0].std(), .04, delta=.0048)
            np.testing.assert_allclose(np.sqrt(12)*a.mean(axis=0)/a.std(axis=0), .5, atol=.14)
            np.testing.assert_allclose(alt[:, 0]-a[:, 0], .02*.5/np.sqrt(12), rtol=1e-12)
            np.testing.assert_array_equal(alt[:, 1:], a[:, 1:])
            rho = np.corrcoef(b[1:, 0], b[:-1, 0])[0, 1]
            self.assertAlmostEqual(rho, .6 if '_ar60' in scenario else 0., delta=.04)
            if scenario == 'gaussian_sv95':
                self.assertGreater(np.corrcoef(b[1:, 0]**2, b[:-1, 0]**2)[0, 1], .12)

    def test_streams_reproducible_and_separated_by_trial_and_branch(self):
        x, seed_x = simulation_streams(53, 2, 7)
        y, seed_y = simulation_streams(53, 2, 7)
        z, seed_z = simulation_streams(53, 2, 8)
        np.testing.assert_array_equal(x.normal(size=20), y.normal(size=20))
        self.assertEqual(seed_x, seed_y)
        self.assertNotEqual(seed_x, seed_z)
        self.assertFalse(np.array_equal(x.normal(size=20), z.normal(size=20)))

    def test_event_logic_uses_nonzero_alternative_truth_and_preserves_false_positives(self):
        def band(lo, hi):
            return {'simultaneous_low_95': lo, 'simultaneous_high_95': hi, 'pointwise_low_95': lo, 'pointwise_high_95': hi}
        null = {'bands': [band(-1, 1), band(.1, 1)], 'joint_radius': .9}
        alt = {'bands': [band(.4, .6), band(-1, 1)]}
        trace = _events(null, alt)
        flags = [(trace[0] >> i) & 1 for i in range(len(EVENTS))]
        self.assertEqual(flags, [0, 1, 1, 1, 1, 1, 0])
        result = _summarize([trace, trace])
        self.assertEqual(result['rates']['alternative_joint_coverage']['count'], 2)
        self.assertAlmostEqual(result['mean_joint_width'], 1.8)
        self.assertEqual(result['rates']['null_joint_coverage']['rate'], 0.)

    def test_all_grid_cells_have_complete_bounded_trial_diagnostics(self):
        self.assertEqual(set(self.record['results']), set(SCENARIOS))
        self.assertNotIn('returns', self.record)
        for grid in self.record['trial_diagnostics'].values():
            self.assertEqual(set(grid), {'1', '3', '6', '12', '24'})
            for trace in grid.values():
                self.assertEqual(len(trace), 10)
                self.assertTrue(all(len(row) == 2 for row in trace))
        self.assertLess(self.path.stat().st_size, 50000)

    def test_replay_counts_and_frozen_scalar_spot_checks(self):
        result = replay_report(self.path)
        self.assertEqual(result['trial_rows_checked'], 200)
        self.assertEqual(result['metric_groups_verified'], 140)
        self.assertEqual(result['frozen_bootstrap_spot_checks'], 40)
        self.assertFalse(result['is_new_market_validation'])

    def test_tampered_trace_counts_protocol_and_reference_are_rejected(self):
        mutations = [
            lambda r: r['results']['gaussian_iid']['3']['rates']['null_joint_coverage'].__setitem__('count', 999),
            lambda r: r['trial_diagnostics']['gaussian_iid']['3'][0].__setitem__(1, -1),
            lambda r: r['trial_diagnostics']['gaussian_iid']['3'][1].__setitem__(0, True),
            lambda r: r['trial_diagnostics']['gaussian_iid'].pop('24'),
            lambda r: r['protocol'].__setitem__('alternative_first_sharpe_increment', .75),
            lambda r: r['protocol_reference'].__setitem__('file', '../'+r['protocol_reference']['file']),
            lambda r: r['protocol_reference'].__setitem__('sha256', '0'*64)]
        for mutate in mutations:
            bad = copy.deepcopy(self.record); mutate(bad)
            with self.assertRaises(ValueError):
                verify_sharpe_calibration(bad, self.store.root)

    def test_cli_saves_protocol_before_computation_and_adds_no_market_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = BoundedStore(Path(tmp))
            baseline = build_library(store, catalog())['evidence_count']
            def run(protocol, **kwargs):
                files = list(store.root.glob('run-*.json'))
                self.assertEqual(len(files), 1)
                saved = json.loads(files[0].read_text(encoding='utf-8'))
                same(protocol, saved['protocol'], 'saved before computation')
                return copy.deepcopy(self.record)
            with patch('digalpha.cli.run_sharpe_calibration', side_effect=run), patch('digalpha.network.request_bytes', side_effect=AssertionError('No HTTP')), redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()):
                self.assertEqual(main(['--store', tmp, 'calibrate-sharpe', '--trials', '10', '--bootstrap-repeats', '99']), 0)
            output = json.loads(stdout.getvalue())
            self.assertEqual(replay_report(output['json'])['frozen_bootstrap_spot_checks'], 40)
            self.assertEqual(build_library(store, catalog())['evidence_count'], baseline)
            self.assertFalse((store.root/'llm_usage.json').exists())
            page = render_report(json.loads(Path(output['json']).read_text(encoding='utf-8')))
            self.assertIn('不等于年度收益 Sharpe', page)
            self.assertIn('gaussian_sv95', page)
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(main(['--store', tmp, 'verify-study', output['json']]), 0)

    def test_cli_failure_keeps_protocol_and_records_error(self):
        with tempfile.TemporaryDirectory() as tmp, patch('digalpha.cli.run_sharpe_calibration', side_effect=ValueError('controlled failure')), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(main(['--store', tmp, 'calibrate-sharpe', '--trials', '10', '--bootstrap-repeats', '99']), 2)
            kinds = {json.loads(p.read_text(encoding='utf-8'))['kind'] for p in Path(tmp).glob('run-*.json')}
            self.assertEqual(kinds, {'sharpe_interval_calibration_protocol', 'sharpe_calibration_failure'})

    def test_library_keeps_full_calibration_grid_outside_factor_evidence_and_cache_omits_trials(self):
        full = build_library(self.store, catalog())
        cached = build_library_cached(self.store, catalog())
        self.assertEqual(library_digest(full), library_digest(cached))
        self.assertEqual(full['evidence_count'], 0)
        self.assertEqual(len(full['inference_checks']), 1)
        self.assertEqual(len(full['inference_checks'][0]['coverage_grid']), 20)
        projected = project_record(self.record)
        self.assertNotIn('trial_diagnostics', projected)
        self.assertNotIn('processes', projected['protocol'])
        html = render_library(full)
        self.assertEqual(html.count('class="inference-cell"'), 20)
        self.assertIn('历史正区间仍是探索性记录', html)
        self.assertIn(self.path.with_suffix('.html').name, html)

    def test_protocol_resource_bounds_and_unrecognized_changes(self):
        for kwargs in [{'trials': 9}, {'trials': 201}, {'trials': True}, {'bootstrap_repeats': 98}, {'bootstrap_repeats': 2000}, {'seed': -1}, {'seed': 2**32}]:
            with self.assertRaises(ValueError):
                calibration_protocol(**kwargs)
        bad = copy.deepcopy(self.protocol); bad['months'] = 118
        with self.assertRaises(ValueError):
            run_sharpe_calibration(bad)


if __name__ == '__main__':
    unittest.main()
