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
from digalpha.hedge_controls import control_pairs, control_protocol, prepare_control_weights, run_hedge_controls
from digalpha.hedge_controls_replay import verify_hedge_controls
from digalpha.library import build_library
from digalpha.library_cache import build_library_cached
from digalpha.library_benchmark import library_digest
from digalpha.report import save_report, render_report
from digalpha.replay import replay_report
from digalpha.size_hedge import hedge_inputs
from digalpha.size_momentum import run_size_momentum
from digalpha.size_momentum_data import INPUT_COLUMNS
from digalpha.storage import BoundedStore
from digalpha.study_inputs import load_size_input_report


def fixture():
    rng = np.random.default_rng(915)
    a = rng.normal(.006, .04, (696, 12)); a[:, 11] = .002
    a[:, 8] = .5*(a[:, 1]-a[:, 0]+a[:, 3]-a[:, 2])
    return pd.DataFrame(a, index=pd.period_range('1964-01', periods=696, freq='M'), columns=INPUT_COLUMNS)


class HedgeControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = fixture()
        cls.source_record = run_size_momentum(cls.frame, repeats=99)
        cls.source_record['data_kind'] = 'synthetic'
        cls.study = run_hedge_controls(cls.frame, repeats=99)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = BoundedStore(Path(self.temp.name))
        self.source = Path(save_report(self.store, copy.deepcopy(self.source_record))['json'])
        _, self.reference, _, _ = load_size_input_report(self.source)

    def tearDown(self):
        self.temp.cleanup()

    def record(self):
        r = copy.deepcopy(self.study)
        r.update(input_reference=self.reference, derived_input_sha256=self.reference['derived_input_sha256'], data_kind='synthetic')
        return r

    def test_launch_equals_first_causal_target_and_development_mean_is_normalized(self):
        old = hedge_inputs(self.frame)[2]
        _, _, weights, params = prepare_control_weights(self.frame)
        for group in ('balanced', 'small', 'big'):
            rolling = old[group+'.rolling60_lag2']
            np.testing.assert_array_equal(weights[group+'.launch_frozen'][0], rolling[636])
            np.testing.assert_array_equal(weights[group+'.rolling60_lag2'][0], rolling[636])
            np.testing.assert_array_equal(weights[group+'.launch_frozen'], np.tile(rolling[636], (60, 1)))
            mean = rolling[312:636].mean(axis=0)
            np.testing.assert_allclose(params[group]['development_frozen_target'], mean*2/(2*mean[0]+abs(mean[1])))
        for w in weights.values():
            np.testing.assert_allclose(2*w[:, 0]+abs(w[:, 1]), 2, atol=1e-13)

    def test_all_evaluation_values_can_change_without_changing_static_targets(self):
        _, _, original, params = prepare_control_weights(self.frame)
        changed = self.frame.copy(); changed.iloc[636:, :4] += np.arange(60)[:, None]*.02
        _, _, altered, changed_params = prepare_control_weights(changed)
        self.assertEqual(params, changed_params)
        for name in original:
            if not name.endswith('rolling60_lag2'):
                np.testing.assert_array_equal(original[name], altered[name])
        prefix = prepare_control_weights(self.frame.iloc[:680])[2]
        for name in original:
            np.testing.assert_array_equal(original[name][:44], prefix[name])

    def test_calendar_no_phantom_development_backtest_and_full_setting_family(self):
        r = self.study
        self.assertEqual((r['launch_beta_window_first'], r['launch_beta_window_last']), ('2011-12', '2016-11'))
        self.assertEqual((r['development_target_first'], r['development_target_last']), ('1990-01', '2016-12'))
        self.assertNotIn('phases', r)
        self.assertEqual(len(r['books']), 12)
        self.assertEqual(len(control_pairs()), 15)
        self.assertEqual(len(r['block_seed_sensitivity']), 10)
        self.assertTrue(all(s['family_size'] == 15 and s['repetitions'] == 99 for s in r['block_seed_sensitivity'].values()))
        self.assertIn('FOLLOW_UP_AFTER_PRIOR_RESULTS', control_protocol()['research_timing'])

    def test_rolling_library_comparison_is_incremental_not_only_unhedged(self):
        for g in ('balanced', 'small', 'big'):
            self.assertEqual(self.study['books'][g+'.rolling60_lag2']['comparison_reference'], g+'.launch_frozen')
            self.assertEqual(self.study['books'][g+'.development_frozen']['comparison_reference'], g+'.unhedged')
        save_report(self.store, self.record())
        full, cached = build_library(self.store, catalog()), build_library_cached(self.store, catalog())
        self.assertEqual(library_digest(full), library_digest(cached))
        row = next(r for r in full['entries'] if r['key']=='synthetic.hedge_controls:balanced.rolling60_lag2')
        self.assertEqual(row['evidence'][0]['comparison_reference'], 'balanced.launch_frozen')

    def test_independent_replay_and_tamper_of_target_role_or_long_block(self):
        r = self.record()
        result = verify_hedge_controls(r, self.store.root)
        self.assertEqual(result['paired_intervals_verified'], 150)
        self.assertEqual(result['evaluation_monthly_book_rows_checked'], 720)
        edits = [lambda x: x['frozen_parameters']['small']['launch_target'].__setitem__(0, 9),
                 lambda x: x['books']['balanced.rolling60_lag2'].__setitem__('comparison_reference', 'balanced.unhedged'),
                 lambda x: x['block_seed_sensitivity']['block24_seed23017']['comparisons'][0]['paired_sharpe_difference'].__setitem__('difference', 9)]
        for edit in edits:
            bad = copy.deepcopy(r); edit(bad)
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                verify_hedge_controls(bad, self.store.root)

    def test_cli_preregistration_offline_reference_replay_and_html(self):
        def run(frame, **kwargs):
            self.assertEqual(len(list(self.store.root.glob('plan-*.json'))), 1)
            return copy.deepcopy(self.study)
        with patch('digalpha.cli.run_hedge_controls', side_effect=run), patch('digalpha.network.request_bytes', side_effect=AssertionError('No network')), redirect_stdout(io.StringIO()):
            self.assertEqual(main(['--store', str(self.store.root), 'hedge-controls', str(self.source), '--bootstrap-repeats', '99']), 0)
        path = next(p for p in self.store.root.glob('run-*.json') if p != self.source)
        result = replay_report(path)
        self.assertEqual(result['paired_intervals_verified'], 150)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(['--store', str(self.store.root), 'verify-study', str(path)]), 0)
        saved = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(saved['data_identity']['download_bytes'], 0)
        self.assertNotIn('input_trace', saved)
        page = render_report(saved)
        self.assertIn('block24_seed23017', page)
        self.assertIn('不是新的独立留出', page)


if __name__ == '__main__':
    unittest.main()
