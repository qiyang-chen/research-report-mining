import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from digalpha.cli import catalog, main
from digalpha.library import build_library
from digalpha.library_cache import build_library_cached
from digalpha.library_benchmark import library_digest
from digalpha.report import save_report, render_report
from digalpha.replay import replay_report
from digalpha.size_momentum import run_size_momentum
from digalpha.size_momentum_data import INPUT_COLUMNS
from digalpha.size_hedge import hedge_inputs, hedge_paths, hedge_specs, hedge_pairs, hedge_protocol, run_size_hedge
from digalpha.size_hedge_replay import reference_hedge_inputs, verify_size_hedge
from digalpha.study_inputs import load_size_input_report, resolve_size_input_reference
from digalpha.storage import BoundedStore
from digalpha.hedge_attribution import exposure_timing_attribution, audit_hedge_attribution


def fixture():
    rng = np.random.default_rng(862)
    a = rng.normal(.005, .04, (696, 12)); a[:, 11] = .002
    a[:, 8] = (a[:, 1]-a[:, 0]+a[:, 3]-a[:, 2])/2
    return pd.DataFrame(a, index=pd.period_range('1964-01', periods=696, freq='M'), columns=INPUT_COLUMNS)


class SizeHedgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = fixture()
        cls.source_record = run_size_momentum(cls.frame, repeats=99)
        cls.source_record['data_kind'] = 'synthetic'
        cls.source_record['data_identity'] = {'source_scope': 'synthetic_size_fixture', 'derived_input_sha256': cls.source_record['derived_input_sha256']}
        cls.study = run_size_hedge(cls.frame, repeats=99)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = BoundedStore(Path(self.temp.name))
        self.source = Path(save_report(self.store, copy.deepcopy(self.source_record))['json'])
        _, self.reference, _, _ = load_size_input_report(self.source)

    def tearDown(self):
        self.temp.cleanup()

    def record(self):
        r = copy.deepcopy(self.study)
        r['input_reference'] = self.reference
        r['derived_input_sha256'] = self.reference['derived_input_sha256']
        r['data_kind'] = 'synthetic'
        return r

    def test_fixed_family_and_no_traded_calibration_weights(self):
        self.assertEqual(len(hedge_specs()), 9)
        self.assertEqual(len(hedge_pairs()), 9)
        self.assertEqual(hedge_protocol()['primary_comparison'], ['balanced.rolling60_lag2', 'balanced.frozen'])
        weights = hedge_inputs(self.frame)[2]
        for name, w in weights.items():
            self.assertTrue(np.isnan(w[:312]).all())
            np.testing.assert_allclose(2*w[312:, 0]+abs(w[312:, 1]), 2, atol=1e-14)
            self.assertTrue((w[312:, 0] >= 0).all())

    def test_batched_covariance_matches_independent_ols_refits(self):
        result = hedge_inputs(self.frame)
        reference = reference_hedge_inputs(self.frame)
        for name, weights in result[2].items():
            np.testing.assert_allclose(weights[312:], reference[2][name][312:], rtol=1e-12, atol=1e-13)
        for group in ('balanced', 'small', 'big'):
            np.testing.assert_allclose(result[4][group][61:], reference[3][group][61:], atol=1e-13)

    def test_future_prefix_and_exact_last_included_month(self):
        original = hedge_inputs(self.frame)[2]
        modified = self.frame.copy(); modified.iloc[680:, :4] += .7
        future = hedge_inputs(modified)[2]
        prefix = hedge_inputs(self.frame.iloc[:680])[2]
        for name in original:
            np.testing.assert_array_equal(original[name][312:680], future[name][312:680])
            np.testing.assert_array_equal(original[name][312:680], prefix[name][312:])
        at = 665
        recent = self.frame.copy(); recent.iloc[at-1, 1] += 1.
        included = self.frame.copy(); included.iloc[at-2, 1] += 1.
        np.testing.assert_array_equal(original['small.rolling60_lag2'][at], hedge_inputs(recent)[2]['small.rolling60_lag2'][at])
        self.assertFalse(np.allclose(original['small.rolling60_lag2'][at], hedge_inputs(included)[2]['small.rolling60_lag2'][at]))

    def test_known_beta_and_zero_market_variance(self):
        frame = self.frame.copy(); m = frame['Mkt-RF'].to_numpy(); rf = frame['RF'].to_numpy()
        for group in ('small', 'big'):
            frame['vw_'+group+'_high'] = rf+.5*m+.001
            frame['vw_'+group+'_low'] = rf+1.5*m+.001
        _, _, weights, _, rolling, frozen = hedge_inputs(frame)
        np.testing.assert_allclose(frozen['balanced'], [.5, 1.5], atol=1e-13)
        np.testing.assert_allclose(rolling['balanced'][61:], np.tile([.5, 1.5], (len(frame)-61, 1)), atol=1e-13)
        np.testing.assert_allclose(weights['balanced.rolling60_lag2'][312:], 2/3, atol=1e-13)
        frame['Mkt-RF'] = 0.
        with self.assertRaisesRegex(ValueError, 'variance'):
            hedge_inputs(frame)

    def test_hand_accounted_signs_entry_exit_borrow_and_financing(self):
        weights = np.array([[1., 0.], [.5, 1.], [.8, -.4]])
        gross, net, components, change, trade, borrow, financing = hedge_paths(np.array([.1, -.1, .05]), np.array([.04, .02, -.03]), weights, (10, 100, 50))
        np.testing.assert_allclose(gross, [.1, -.03, .052])
        np.testing.assert_allclose(change, [2, 2, 4])
        np.testing.assert_allclose(borrow, np.array([1, .5, 1.2])*.01/12)
        np.testing.assert_allclose(financing, [0, .005/12, 0])
        np.testing.assert_allclose(net, gross-trade-borrow-financing)
        np.testing.assert_allclose(components.sum(axis=1), gross)
        self.assertAlmostEqual(net[-1], .047)

    def test_attribution_is_complete_and_input_matrix_not_duplicated(self):
        for book in self.study['books'].values():
            gross = book['annualized_momentum_contribution']+book['annualized_market_contribution']
            costs = book['annualized_trade_proxy']+book['annualized_short_borrow_proxy']+book['annualized_market_financing_proxy']
            self.assertAlmostEqual(gross, book['gross']['annualized_mean_excess_return'])
            self.assertAlmostEqual(gross-costs, book['cost_proxy_adjusted']['annualized_mean_excess_return'])
        self.assertNotIn('input_trace', self.study)
        self.assertEqual(len(self.study['phases']['bridge']['books']), 9)

    def test_ex_post_covariance_identity_and_constant_weight_negative_control(self):
        s = np.linspace(-.05, .08, 36); m = np.sin(np.arange(36))*.03
        h = .3+.1*np.cos(np.arange(36)); w = 1-h/2
        result = exposure_timing_attribution(s, m, np.column_stack([w, h]))
        expected = 12*(np.cov(w, s, ddof=0)[0, 1]+np.cov(h, m, ddof=0)[0, 1])
        self.assertAlmostEqual(result['annualized_total_dynamic_minus_constant_gross'], expected)
        static = exposure_timing_attribution(s, m, np.tile([.8, .4], (36, 1)))
        self.assertAlmostEqual(static['annualized_total_dynamic_minus_constant_gross'], 0)
        signed = exposure_timing_attribution(s, m, np.column_stack([np.full(36, .75), np.tile([-.5, .5], 18)]))
        self.assertAlmostEqual(signed['mean_original_gross_target'], 2)
        self.assertAlmostEqual(signed['constant_mean_exposure_gross_target'], 1.5)

    def test_ex_post_audit_preserves_source_and_does_not_create_candidate_evidence(self):
        study_path = Path(save_report(self.store, self.record())['json'])
        original = study_path.read_bytes()
        result = audit_hedge_attribution(study_path)
        self.assertFalse(result['is_tradable_candidate_family'])
        self.assertFalse(result['is_new_market_validation'])
        self.assertIn('POST_RESULT', result['analysis_timing'])
        before = build_library(self.store, catalog())
        save_report(self.store, result)
        after = build_library(self.store, catalog())
        self.assertEqual(before['evidence_count'], after['evidence_count'])
        self.assertEqual(study_path.read_bytes(), original)
        self.assertIn('全评价期平均仓位含有未来信息', render_report(result))

    def test_input_hash_reference_and_no_network(self):
        with patch('digalpha.network.request_bytes', side_effect=AssertionError('No network allowed')):
            frame, _, kind = resolve_size_input_reference(self.reference, self.store.root)
        np.testing.assert_array_equal(frame.to_numpy(), self.frame.to_numpy())
        self.assertEqual(kind, 'synthetic')
        source = json.loads(self.source.read_text(encoding='utf-8')); source['unrelated_note'] = 'changed after reference'
        self.source.write_text(json.dumps(source), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'fingerprint changed'):
            resolve_size_input_reference(self.reference, self.store.root)

    def test_input_schema_digest_duplicate_keys_and_bounds(self):
        original = self.source.read_bytes()
        source = json.loads(original); source['input_trace']['values'][0][0] += .01
        self.source.write_text(json.dumps(source))
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            load_size_input_report(self.source)
        self.source.write_bytes(original.replace(b'"kind":', b'"kind":"duplicate","kind":', 1))
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            load_size_input_report(self.source)
        self.source.write_bytes(b' '*(2*1024**2+1))
        with self.assertRaisesRegex(ValueError, '2 MiB'):
            load_size_input_report(self.source)
        for name in ('../run-source.json', 'sub/run-source.json', 'C:run-source.json'):
            bad = {**self.reference, 'source_report_file': name}
            with self.assertRaisesRegex(ValueError, 'neighboring'):
                resolve_size_input_reference(bad, self.store.root)

    def test_independent_replay_and_tamper_rejection(self):
        record = self.record()
        result = verify_size_hedge(record, self.store.root)
        self.assertEqual(result['evaluation_monthly_book_rows_checked'], 540)
        self.assertEqual(result['paired_intervals_verified'], 27)
        edits = [lambda r: r['books']['balanced.frozen']['monthly']['weights'][0].__setitem__(1, 3),
                 lambda r: r['books']['big.unhedged'].__setitem__('annualized_short_borrow_proxy', 3),
                 lambda r: r['leg_market_betas']['evaluation_rolling']['small'][0].__setitem__(1, 3),
                 lambda r: r['block_sensitivity']['6']['comparisons'][0]['paired_sharpe_difference'].__setitem__('difference', 3)]
        for edit in edits:
            modified = copy.deepcopy(record); edit(modified)
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                verify_size_hedge(modified, self.store.root)

    def test_cli_registers_then_evaluates_and_reference_replay_and_index(self):
        def evaluate(frame, **kwargs):
            self.assertEqual(len(list(self.store.root.glob('plan-*.json'))), 1)
            return copy.deepcopy(self.study)
        with patch('digalpha.cli.run_size_hedge', side_effect=evaluate), patch('digalpha.network.request_bytes', side_effect=AssertionError('Offline command')), redirect_stdout(io.StringIO()):
            self.assertEqual(main(['--store', str(self.store.root), 'size-hedge', str(self.source), '--bootstrap-repeats', '99']), 0)
        created = next(p for p in self.store.root.glob('run-*.json') if p != self.source)
        saved = json.loads(created.read_text(encoding='utf-8'))
        self.assertNotIn('input_trace', saved)
        self.assertEqual(saved['data_identity']['download_bytes'], 0)
        self.assertEqual(replay_report(created)['paired_intervals_verified'], 27)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(['--store', str(self.store.root), 'verify-study', str(created)]), 0)
        full, cached = build_library(self.store, catalog()), build_library_cached(self.store, catalog())
        self.assertEqual(library_digest(full), library_digest(cached))
        self.assertEqual(full['namespace_counts']['synthetic.size_hedge'], 9)
        self.assertEqual(full['unresolved_plans'], [])
        page = render_report(saved)
        self.assertIn('balanced.rolling60_lag2 vs balanced.frozen', page)
        self.assertIn('权益总敞口统一为 2', page)


if __name__ == '__main__':
    unittest.main()
