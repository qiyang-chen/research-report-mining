from contextlib import redirect_stdout, redirect_stderr
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import test_china_complete_case as complete
from test_china_attribution import parent, REFERENCE
from digalpha.china_attribution import run_attribution, read_parent, MODELS, validate_summary
from digalpha.china_stability import (series_stability, validate_monthly, run_stability,
    read_sources, command, METRICS, verify_bound_result)
from digalpha.cli import main
from digalpha.library import build_library
from digalpha.library_cache import build_library_cached
from digalpha.report import save_report
from digalpha.snapshots import export_snapshot, restore_snapshot
from digalpha.storage import BoundedStore


class StabilityMathTests(unittest.TestCase):
    def test_omissions_and_years_match_independent_scalar_calculation(self):
        dates = ['2019-10-31', '2019-11-30', '2019-12-31', '2020-01-31', '2020-02-29']
        values = [.01, -.02, .03, .04, -.10]
        s = series_stability(dates, dates, values)
        self.assertAlmostEqual(s['mean'], -.04/5); self.assertEqual(s['median'], .01)
        self.assertAlmostEqual(s['omit_best_month']['mean'], -.08/4)
        self.assertAlmostEqual(s['omit_worst_month']['mean'], .06/4)
        self.assertAlmostEqual(s['omit_top3_absolute_months_including_ties']['mean'], -.01/2)
        self.assertAlmostEqual(s['top3_absolute_contribution_fraction'], .17/.20)
        self.assertEqual(s['positive_months'], 3)
        self.assertAlmostEqual(s['annual'][0]['mean'], .02/3)
        self.assertAlmostEqual(s['annual'][0]['leave_year_out_mean'], -.06/2)
        self.assertAlmostEqual(s['annual'][1]['leave_year_out_mean'], .02/3)

    def test_cutoff_ties_remove_all_tied_months_including_both_signs(self):
        dates = [f'2020-0{i}-01' for i in range(1, 7)]
        s = series_stability(dates, dates, [5., 4., -3., 3., -3., 1.])
        omitted = s['omit_top3_absolute_months_including_ties']
        self.assertEqual(omitted['removed_months'], dates[:5]); self.assertEqual(omitted['mean'], 1.)
        self.assertEqual(omitted['remaining_months'], 1)
        tied = series_stability(dates, dates, [1., 1., -1., -1., 0., 0.])
        self.assertEqual(tied['omit_best_month']['removed_months'], dates[:1])
        self.assertEqual(tied['omit_worst_month']['removed_months'], dates[2:3])

    def test_missing_months_and_unobserved_year_are_not_filled_with_zero(self):
        planned = ['2019-12-31', '2020-01-31', '2020-02-29', '2021-01-31']
        s = series_stability(planned, planned[:1]+planned[2:3], [.02, .04])
        self.assertEqual(s['missing_months'], 2); self.assertAlmostEqual(s['mean'], .03)
        self.assertEqual(s['annual'][1]['planned_months'], 2)
        self.assertEqual(s['annual'][1]['observed_months'], 1)
        self.assertTrue(s['annual'][1]['partial_calendar_year'])
        self.assertIsNone(s['annual'][2]['mean']); self.assertIsNone(s['annual'][2]['leave_year_out_mean'])
        self.assertEqual(s['annual'][2]['leave_year_out_months'], 2)

    def test_empty_singleton_and_zero_samples_do_not_invent_estimates(self):
        empty = series_stability([], [], [])
        self.assertIsNone(empty['mean']); self.assertIsNone(empty['positive_fraction'])
        single = series_stability(['2020-01-31'], ['2020-01-31'], [.01])
        self.assertIsNone(single['omit_best_month']['mean'])
        self.assertIsNone(single['annual'][0]['leave_year_out_mean'])
        dates = ['2020-01-31', '2020-02-29']
        zeros = series_stability(dates, dates, [0., 0.])
        self.assertEqual(zeros['zero_months'], 2); self.assertIsNone(zeros['top3_absolute_contribution_fraction'])
        tiny = series_stability(dates, dates, [-1e-13, 1e-13])
        self.assertEqual(tiny['zero_months'], 2)

    def test_invalid_dates_order_duplicates_values_and_bounds_fail(self):
        for planned, observed, values in [(['bad'], ['bad'], [1.]),
                (['2020-01-31']*2, ['2020-01-31'], [1.]),
                (['2020-02-29', '2020-01-31'], [], []),
                ([], ['2020-01-31'], [1.]),
                (['2020-01-31'], ['2020-01-31'], [True]),
                (['2020-01-31'], ['2020-01-31'], [float('nan')]),
                (['2020-01-31'], ['2020-01-31'], [])]:
            with self.subTest(planned=planned, values=values), self.assertRaises(ValueError):
                series_stability(planned, observed, values)


class StabilityMonthlyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = complete.fixture(); cls.parent = parent(data)
        cls.source = run_attribution(data, cls.parent, REFERENCE)

    def test_valid_source_aggregates_recomputed_without_mutation(self):
        source = copy.deepcopy(self.source); before = copy.deepcopy(source)
        audit = validate_monthly(source, self.parent)
        self.assertEqual(source, before); self.assertEqual(audit['monthly_book_rows_checked'], 18*4*2)
        self.assertGreater(audit['aggregate_fields_checked'], 1000)
        self.assertFalse(audit['market_prices_reverified']); self.assertFalse(audit['regression_models_refitted'])

    def test_monthly_tamper_rejected_even_when_published_summary_still_valid(self):
        source = copy.deepcopy(self.source)
        row = source['books']['ideal'][MODELS[0]][0]
        row['residual_spread'] += .01; row['modeled_spread'] -= .01; row['size_contribution'] -= .01
        validate_summary(source)  # Aggregate-only validation cannot detect this.
        with self.assertRaisesRegex(ValueError, 'Aggregate'): validate_monthly(source, self.parent)

    def test_summary_tamper_with_preserved_component_identity_is_rejected(self):
        source = copy.deepcopy(self.source)
        row = source['summary']['all'][MODELS[0]]['ideal']
        row['residual_spread']['mean'] += .01; row['modeled_spread']['mean'] -= .01; row['size_contribution']['mean'] -= .01
        validate_summary(source)
        with self.assertRaisesRegex(ValueError, 'Aggregate'): validate_monthly(source, self.parent)

    def test_truncated_calendar_book_and_incorrect_model_coverage_fail(self):
        for mutation in ('date', 'book', 'coverage', 'degrees', 'nan'):
            source = copy.deepcopy(self.source)
            if mutation == 'date': source['dates'][0]['entry'] = '2030-01-01'
            elif mutation == 'book': source['books']['ideal'][MODELS[0]].pop()
            elif mutation == 'coverage': source['quality']['fitted_months'][MODELS[0]] -= 1
            elif mutation == 'degrees': source['model_diagnostics'][MODELS[0]][0]['residual_degrees'] = True
            else: source['books']['ideal'][MODELS[0]][0]['partial_rank_ic'] = float('nan')
            with self.subTest(mutation=mutation), self.assertRaises(ValueError): validate_monthly(source, self.parent)

    def test_both_models_and_both_candidates_share_one_joint_calendar(self):
        data = complete.fixture()
        # Only the style model is singular in this month; the simpler model fits.
        data.features[0, :, 2] = np.log(data.contexts['size'][0])
        source = run_attribution(data, parent(data), REFERENCE)
        self.assertEqual(source['model_diagnostics'][MODELS[0]][0]['status'], 'fitted')
        self.assertEqual(source['model_diagnostics'][MODELS[1]][0]['status'], 'rank_deficient')
        result = run_stability(source, REFERENCE, REFERENCE, {})
        for pair in result['summary']['all']:
            self.assertEqual(pair['joint_months'], 17)
            for m in pair['metrics'].values(): self.assertEqual(m['observed_months'], 17)
        self.assertFalse(result['quality']['promotion_allowed']); self.assertFalse(result['is_new_market_validation'])

    def test_unavailable_groups_and_months_remain_missing(self):
        data = complete.fixture(); data.features[:, :, 0] = np.arange(1, 61)/1000
        data.forward[0, :3] = np.nan; data.features[1, :21] = np.nan
        p = parent(data); source = run_attribution(data, p, REFERENCE); validate_monthly(source, p)
        result = run_stability(source, REFERENCE, REFERENCE, {})
        pair = result['summary']['all'][0]
        self.assertEqual(pair['joint_months'], 16); self.assertEqual(pair['missing_months'], 2)
        self.assertEqual(result['summary']['development'][0]['joint_months'], 0)


class StabilitySourceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.root = Path(temp.name); self.store = BoundedStore(self.root/'store')
        data = complete.fixture(); p = parent(data)
        self.parent_path = Path(save_report(self.store, p)['json'])
        saved, ref = read_parent(self.parent_path)
        self.source_path = Path(save_report(self.store, run_attribution(data, saved, ref))['json'])

    def call(self, args):
        out = io.StringIO(); err = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err): code = main(args)
        self.assertEqual(code, 0, err.getvalue()); return json.loads(out.getvalue())

    def test_cli_replay_uses_only_reports_and_preserves_sources(self):
        before = {p.name: p.read_bytes() for p in self.store.root.iterdir()}
        old_open = Path.open
        def report_only(path, *args, **kwargs):
            if path.suffix.lower() in {'.csv', '.zip'}: raise AssertionError('Market data file opened')
            return old_open(path, *args, **kwargs)
        with (patch.object(Path, 'open', report_only), patch('digalpha.china_attribution.fit_model', side_effect=AssertionError('OLS refit')),
                patch('digalpha.china_vwap.load_native_inputs', side_effect=AssertionError('Raw input reload')),
                patch('digalpha.network.build_opener', side_effect=AssertionError('Network'))):
            created = self.call(['--store', str(self.store.root), 'china-stability', str(self.source_path)])
            replay = self.call(['china-stability-replay', created['saved']['json']])
        self.assertEqual(replay['status'], 'matched'); self.assertEqual(replay['network_calls'], 0)
        self.assertEqual(created['input_audit']['market_data_files_opened'], 0)
        self.assertEqual(created['input_audit']['source_report_count'], 2)
        for name, payload in before.items(): self.assertEqual((self.store.root/name).read_bytes(), payload)
        page = Path(created['saved']['html']).read_text(encoding='utf-8')
        self.assertIn('因子改良稳定性检查', page); self.assertIn('部分年份', page)

    def test_library_cold_warm_cache_snapshot_and_grandparent_binding(self):
        command(self.source_path, self.store.root)
        cards = {'sources': [], 'factors': []}; full = build_library(self.store, cards)
        self.assertEqual(full['entry_count'], 4); self.assertEqual(full['evidence_count'], 45)
        self.assertEqual(full['outcome_counts']['synthetic_only'], 45)
        for _ in range(2):
            cached = build_library_cached(self.store, cards)
            self.assertEqual(full, {k: v for k, v in cached.items() if k != 'cache_stats'})
        self.assertGreater(cached['cache_stats']['projection_hits'], 0)
        export_snapshot(self.store, self.root/'snapshot.zip')
        restored = restore_snapshot(self.root/'snapshot.zip', self.root/'restored')
        self.assertEqual(full, build_library(BoundedStore(Path(restored['destination'])), cards))
        self.parent_path.write_bytes(self.parent_path.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError, 'reference changed'): build_library_cached(self.store, cards)

    def test_omission_tamper_and_fabricated_promotion_fail_on_replay(self):
        saved = command(self.source_path, self.store.root)['saved']
        path = Path(saved['json']); original = json.loads(path.read_text(encoding='utf-8'))
        for key in ('mean', 'scope', 'source', 'shape'):
            bad = copy.deepcopy(original)
            if key == 'mean': bad['summary']['all'][0]['metrics'][METRICS[0]]['omit_best_month']['mean'] += .01
            elif key == 'scope': bad['quality']['promotion_allowed'] = True
            elif key == 'source': bad['source_reference']['file'] = '../outside.json'
            else: bad['summary'] = None
            with self.subTest(key=key), self.assertRaises(ValueError): verify_bound_result(bad, self.store.root)

    def test_changed_source_during_computation_prevents_publication(self):
        before = set(self.store.root.iterdir()); original = run_stability
        def mutate(*args):
            result = original(*args)
            self.source_path.write_bytes(self.source_path.read_bytes()+b' ')
            return result
        with patch('digalpha.china_stability.run_stability', mutate), self.assertRaisesRegex(ValueError, 'reference changed'):
            command(self.source_path, self.store.root)
        self.assertEqual(set(self.store.root.iterdir()), before)

    def test_source_shape_errors_are_controlled_and_other_store_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'same research store'): command(self.source_path, self.root/'another')
        source = json.loads(self.source_path.read_text(encoding='utf-8')); del source['books']['ideal']
        self.source_path.write_text(json.dumps(source), encoding='utf-8')
        with self.assertRaises(ValueError): read_sources(self.source_path)


if __name__ == '__main__': unittest.main()
