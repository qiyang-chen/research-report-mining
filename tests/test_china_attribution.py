from contextlib import redirect_stdout, redirect_stderr
import copy
import io
import json
from pathlib import Path
from statistics import correlation
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import test_china_complete_case as complete
import test_china_quote_contract as native
from digalpha.china_attribution import (design, fit_model, decompose, partial_ic, run_attribution,
    validate_summary, MODELS, FIELDS)
from digalpha.china_complete_case import run_complete_study
from digalpha.cli import main
from digalpha.library import build_library
from digalpha.library_cache import build_library_cached
from digalpha.snapshots import export_snapshot, restore_snapshot
from digalpha.storage import BoundedStore

REFERENCE = {'file': 'run-20200101T000000Z-12345678.json', 'run_id': 'run-20200101T000000Z-12345678', 'sha256': 'a'*64}


def parent(data):
    report = run_complete_study(complete.bind(data), 99)
    report['universe'] = 'csi500'
    return report


class AttributionMathTests(unittest.TestCase):
    def setUp(self): self.data = complete.fixture()

    def controls(self):
        return self.data.features[0], self.data.contexts['size'][0], self.data.contexts['industry'][0]

    def test_known_linear_return_components_reconcile_with_scalar_spread(self):
        f, size, industry = self.controls(); x, labels = design(f, size, industry, MODELS[1])
        beta = np.arange(1, x.shape[1]+1)*.002; y = x@beta
        stats, fit = fit_model(f, size, industry, y, MODELS[1])
        self.assertEqual(stats['status'], 'fitted'); self.assertAlmostEqual(stats['r_squared'], 1)
        w = np.r_[np.full(12, 1/12), np.zeros(36), np.full(12, -1/12)]
        d = decompose(w, y, fit)
        self.assertAlmostEqual(d['raw_spread'], sum(y[:12])/12-sum(y[-12:])/12)
        self.assertAlmostEqual(d['residual_spread'], 0, places=13)
        for label in ('size', 'industry', 'volatility', 'past_return'):
            expected = sum(sum(w[i]*x[i, j]*beta[j] for i in range(len(w))) for j, name in enumerate(labels) if name == label)
            self.assertAlmostEqual(d[label+'_contribution'], expected, places=12)

    def test_ols_residual_and_partial_ic_against_independent_normal_equations(self):
        f, size, industry = self.controls(); y = self.data.forward[0]; score = -f[:, 1]
        stats, fit = fit_model(f, size, industry, y, MODELS[1])
        x = fit['x']; expected = y-x@np.linalg.solve(x.T@x, x.T@y)
        np.testing.assert_allclose(fit['residual'], expected, atol=1e-12)
        np.testing.assert_allclose(x.T@fit['residual'], 0, atol=1e-12)
        rank_x, _ = design(f, size, industry, MODELS[1], ranks=True)
        def residual(v):
            r = pd.Series(v).rank().to_numpy()
            return r-rank_x@np.linalg.solve(rank_x.T@rank_x, rank_x.T@r)
        self.assertAlmostEqual(partial_ic(score, fit), correlation(residual(score), residual(y)), places=12)

    def test_rank_deficiency_and_too_few_degrees_remain_unknown(self):
        f, size, industry = self.controls(); size = np.ones_like(size)
        stats, fit = fit_model(f, size, industry, self.data.forward[0], MODELS[0])
        self.assertEqual(stats['status'], 'rank_deficient'); self.assertIsNone(fit)
        stats, fit = fit_model(f, self.data.contexts['size'][0], np.arange(60)%45+1, self.data.forward[0], MODELS[0])
        self.assertEqual(stats['status'], 'insufficient_residual_degrees'); self.assertIsNone(fit)

    def test_no_partial_ic_for_score_absorbed_by_controls_or_constant_returns(self):
        f, size, industry = self.controls()
        _, fit = fit_model(f, size, industry, self.data.forward[0], MODELS[0])
        self.assertIsNone(partial_ic(size, fit))
        _, fit = fit_model(f, size, industry, np.full(60, .01), MODELS[0])
        self.assertIsNone(partial_ic(-f[:, 1], fit))

    def test_permutation_and_conditional_weight_ties_do_not_change_decomposition(self):
        f, size, industry = self.controls(); y = self.data.forward[0]
        w = np.r_[np.full(10, .1), np.zeros(40), np.full(10, -.1)]
        _, fit = fit_model(f, size, industry, y, MODELS[1]); a = decompose(w, y, fit)
        order = np.random.default_rng(12).permutation(60)
        _, fit = fit_model(f[order], size[order], industry[order], y[order], MODELS[1])
        b = decompose(w[order], y[order], fit)
        for key in a: self.assertAlmostEqual(a[key], b[key], places=12)

    def test_invalid_controls_returns_and_nonzero_net_weights_fail(self):
        f, size, industry = self.controls()
        with self.assertRaises(ValueError): design(f, -size, industry, MODELS[0])
        with self.assertRaises(ValueError): design(f, size, industry, 'selected_best')
        with self.assertRaises(ValueError): fit_model(f, size, industry, np.full(60, np.nan), MODELS[0])
        _, fit = fit_model(f, size, industry, self.data.forward[0], MODELS[0])
        with self.assertRaises(ValueError): decompose(np.ones(60)/60, self.data.forward[0], fit)

    def test_parent_results_signals_and_all_observed_group_spreads_are_preserved(self):
        source = parent(self.data); before = copy.deepcopy(source)
        report = run_attribution(self.data, source, REFERENCE); validate_summary(report)
        self.assertEqual(source, before); self.assertEqual(report['signal_sha256'], source['signal_sha256'])
        for name in source['books']:
            for model in MODELS:
                for i, row in enumerate(report['books'][name][model]):
                    self.assertAlmostEqual(row['raw_spread'], source['books'][name][i]['complete_case_spread'])
        self.assertEqual(report['data_kind'], 'synthetic')

    def test_missing_chain_does_not_enter_models_and_group_gates_remain_separate(self):
        self.data.features[:, :, 0] = np.arange(1, 61)/1000
        self.data.forward[0, :3] = np.nan
        report = run_attribution(self.data, parent(self.data), REFERENCE)
        self.assertEqual(report['model_diagnostics'][MODELS[0]][0]['observations'], 57)
        row = report['books']['amplitude'][MODELS[0]][0]
        self.assertIsNone(row['raw_spread']); self.assertIsNotNone(row['partial_rank_ic'])
        self.assertEqual(len(report['dates']), 18)

    def test_joint_month_differences_use_identical_calendar_for_all_components(self):
        self.data.features[:, :, 0] = np.arange(1, 61)/1000
        self.data.forward[0, :3] = np.nan; self.data.forward[1, :21] = np.nan
        report = run_attribution(self.data, parent(self.data), REFERENCE)
        for model in MODELS:
            for pair in report['comparisons']['all'][model]:
                a, b = pair['candidates']
                joint = [i for i in range(18) if all(report['books'][name][model][i]['residual_spread'] is not None for name in (a, b))]
                self.assertEqual(pair['joint_months'], len(joint))
                for field in ('raw_spread', 'modeled_spread', 'residual_spread'):
                    expected = sum(report['books'][a][model][i][field]-report['books'][b][model][i][field] for i in joint)/len(joint)
                    self.assertAlmostEqual(pair[field+'_difference'], expected)
                self.assertAlmostEqual(pair['raw_spread_difference'], pair['modeled_spread_difference']+pair['residual_spread_difference'])

    def test_unavailable_parent_month_keeps_every_diagnostic_unknown(self):
        self.data.features[0, :21] = np.nan
        report = run_attribution(self.data, parent(self.data), REFERENCE)
        for model in MODELS:
            self.assertEqual(report['model_diagnostics'][model][0]['status'], 'parent_sample_unavailable')
            for name in report['books']: self.assertTrue(all(v is None for v in report['books'][name][model][0].values()))

    def test_changed_parent_and_source_arrays_cannot_be_attributed(self):
        source = parent(self.data); source['summary']['all']['ideal']['rank_ic']['mean'] += .01
        with self.assertRaisesRegex(ValueError, 'Parent scientific results'): run_attribution(self.data, source, REFERENCE)
        source = parent(self.data); self.data.forward[0, 0] += .01
        with self.assertRaisesRegex(ValueError, 'matrices changed'): run_attribution(self.data, source, REFERENCE)

    def test_summary_rejects_causal_claims_and_broken_conservation(self):
        report = run_attribution(self.data, parent(self.data), REFERENCE)
        for field in ('causal_identification', 'promotion_allowed', 'execution_certified'):
            bad = copy.deepcopy(report); bad['quality'][field] = True
            with self.assertRaises(ValueError): validate_summary(bad)
        bad = copy.deepcopy(report); bad['summary']['all'][MODELS[0]]['ideal']['residual_spread']['mean'] += .01
        with self.assertRaisesRegex(ValueError, 'reconcile'): validate_summary(bad)
        bad = copy.deepcopy(report); bad['source_reference']['file'] = '../outside.json'
        with self.assertRaises(ValueError): validate_summary(bad)


class AttributionSourceTests(unittest.TestCase):
    def setUp(self):
        self.helper = native.QuoteSourceTests(); self.helper.setUp(); self.addCleanup(self.helper.doCleanups)
        self.root = self.helper.root

    def call(self, args):
        out = io.StringIO(); err = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err): code = main(args)
        self.assertEqual(code, 0, err.getvalue()); return json.loads(out.getvalue())

    def test_cli_replay_library_cache_snapshot_and_parent_binding(self):
        source, context, _ = self.helper.source(); store = BoundedStore(self.root/'store')
        options = ['--qlib-zip', str(source), '--context-root', str(context)]
        with patch('digalpha.network.build_opener', side_effect=AssertionError('No network')):
            base = self.call(['--store', str(store.root), 'china-complete-study', *options, '--bootstrap-repeats', '99'])
            parent_path = Path(base['saved']['json']); before = parent_path.read_bytes()
            result = self.call(['--store', str(store.root), 'china-attribution', str(parent_path), *options])
            path = Path(result['saved']['json']); report = json.loads(path.read_text(encoding='utf-8'))
            self.assertTrue(report['parent_science_reproduced'])
            self.assertEqual(self.call(['china-attribution-replay', str(path), *options])['status'], 'matched')
            self.assertEqual(parent_path.read_bytes(), before)
        self.assertIn('完整样本收益差诊断', Path(result['saved']['html']).read_text(encoding='utf-8'))
        cards = {'sources': [], 'factors': []}; full = build_library(store, cards)
        self.assertEqual(full['entry_count'], 4); self.assertEqual(full['outcome_counts']['diagnostic_only'], 24)
        for _ in range(2): self.assertEqual(full, {k: v for k, v in build_library_cached(store, cards).items() if k != 'cache_stats'})
        export_snapshot(store, self.root/'snapshot.zip'); restored = restore_snapshot(self.root/'snapshot.zip', self.root/'restored')
        self.assertEqual(full, build_library(BoundedStore(Path(restored['destination'])), cards))
        parent_path.write_bytes(before+b' ')
        with self.assertRaisesRegex(ValueError, 'reference changed'): build_library_cached(store, cards)


if __name__ == '__main__': unittest.main()
