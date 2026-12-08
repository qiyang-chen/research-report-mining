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

import test_china_amplitude as amplitude
import test_china_quote_contract as sources
from digalpha.china_complete_case import (protocol, run_complete_study, group_observation,
    validate_complete_summary, METRICS)
from digalpha.china_vwap import CONTRACT, input_digest, run_native_study, load_native_inputs
from digalpha.china_data import CONTEXT, file_digest
from digalpha.china_quote_contract import PRICE_FILE, RETURN_FILE
from digalpha.china_amplitude import factor_scores
from digalpha.cli import main
from digalpha.library import build_library
from digalpha.library_cache import build_library_cached
from digalpha.snapshots import export_snapshot, restore_snapshot
from digalpha.storage import BoundedStore


def fixture():
    """Explicit synthetic native-contract fixture; no real-source certification."""
    data = amplitude.fixture()
    data.identity.update(provider='local_native_vwap_and_invariant_amplitude', return_contract=CONTRACT,
                         archive={'sha256': 'a'*64}, context_references=[
        {'file': Path(f).name, 'sha256': 'b'*64} for f in (PRICE_FILE, RETURN_FILE, *CONTEXT.values())])
    data.audit['native_vwap'] = {'contract': CONTRACT, 'status': 'research_contract_checked',
        'price_repair_applied': False, 'execution_certified': False, 'input_sha256': input_digest(data),
        'archive_sha256': 'a'*64, 'context_sha256': ['b'*64]*5,
        'direction': {'same_pair_comparisons': 100, 'forward_only': 100, 'backward_only': 0,
            'both_ambiguous': 0, 'neither_raw_match': 0, 'forward_price_pairs': 100,
            'backward_price_pairs': 100, 'nonpositive_forward_gross': 0}}
    return data


def bind(data):
    data.audit['native_vwap']['input_sha256'] = input_digest(data)
    return data


class CompleteCaseMathTests(unittest.TestCase):
    def test_one_missing_chain_no_longer_blocks_other_stocks_or_changes_signal(self):
        data = fixture(); original = run_native_study(data, 99)
        data.forward[3, 0] = np.nan; bind(data)
        strict = run_native_study(data, 99); result = run_complete_study(data, 99)
        self.assertIsNone(strict['books']['amplitude'][3]['rank_ic'])
        self.assertEqual(result['signal_sha256'], original['signal_sha256'])
        self.assertEqual(result['dates'][3]['complete_outcomes'], 59)
        self.assertEqual(result['dates'][3]['missing_outcomes'], 1)
        self.assertEqual(result['quality']['evaluated_months'], 18)
        self.assertEqual(result['quality']['strict_complete_months'], 17)
        for name in amplitude.definitions():
            scores = factor_scores(data.features[3], data.contexts['size'][3], data.contexts['industry'][3])[name]
            expected = correlation(pd.Series(scores[1:]).rank(), pd.Series(data.forward[3, 1:]).rank())
            self.assertAlmostEqual(result['books'][name][3]['rank_ic'], expected)

    def test_original_group_membership_not_reranked_after_a_missing_winner(self):
        data = fixture(); data.features[:, :, 0] = np.arange(1, 61)/1000
        data.forward[:] = np.arange(60)/1000
        data.forward[0, 0] = np.nan; bind(data)
        result = run_complete_study(data, 99); row = result['books']['amplitude'][0]
        # Original top quintile is 0..11. Missing 0 is not replaced by stock 12.
        self.assertAlmostEqual(row['top_complete_case_return'], sum(range(1, 12))/11/1000)
        self.assertAlmostEqual(row['top_observed_weight'], 11/12)
        self.assertAlmostEqual(row['top_missing_weight'], 1/12)
        self.assertEqual(row['top_observed_count'], 11)
        self.assertNotEqual(row['top_complete_case_return'], sum(range(1, 13))/12/1000)

    def test_low_group_coverage_blocks_only_affected_statistics(self):
        data = fixture(); data.features[:, :, 0] = np.arange(1, 61)/1000
        data.forward[0, :3] = np.nan; bind(data)
        report = run_complete_study(data, 99); row = report['books']['amplitude'][0]
        self.assertIsNotNone(row['rank_ic']); self.assertIsNotNone(row['bottom_complete_case_return'])
        self.assertIsNone(row['top_complete_case_return']); self.assertIsNone(row['complete_case_spread'])
        self.assertAlmostEqual(row['top_observed_weight'], .75)

    def test_insufficient_outcome_count_fraction_and_signal_months_stay_visible(self):
        data = fixture()
        data.forward[0, :21] = np.nan  # fewer than 40
        data.forward[1, :13] = np.nan  # 47/60 < 80%, even though count > 40
        data.features[2, :21] = np.nan
        bind(data); result = run_complete_study(data, 99)
        self.assertEqual([r['status'] for r in result['dates'][:3]],
                         ['insufficient_complete_outcomes']*2+['insufficient_signal_universe'])
        self.assertEqual(len(result['dates']), 18)
        self.assertEqual(result['quality']['evaluated_months'], 15)
        self.assertEqual(result['summary']['all']['ideal']['rank_ic']['missing_periods'], 3)
        self.assertTrue(all(result['books'][name][0][key] is None for name in amplitude.definitions() for key in METRICS))

    def test_outcome_values_missingness_and_future_restrictions_never_change_signals(self):
        data = fixture(); before = run_complete_study(data, 99)
        data.forward[:] = data.forward[:, ::-1]; data.forward[:, 2] = np.nan
        data.entry_bad[:] = True; data.exit_bad[:] = True; bind(data)
        after = run_complete_study(data, 99)
        self.assertEqual(before['signal_sha256'], after['signal_sha256'])
        self.assertNotEqual(before['outcome_sample_sha256'], after['outcome_sample_sha256'])
        self.assertEqual(after['quality']['evaluated_months'], 18)
        self.assertAlmostEqual(after['books']['ideal'][0]['entry_blocked_target_weight'], 1)

    def test_all_missing_and_invalid_gross_remain_unknown_without_zero_fill(self):
        data = fixture(); data.forward[0] = np.nan; data.forward[1] = -1; bind(data)
        result = run_complete_study(data, 99)
        for row in result['dates'][:2]:
            self.assertEqual(row['complete_outcomes'], 0)
            self.assertIsNone(row['complete_case_universe_mean'])
        for name in amplitude.definitions():
            self.assertIsNone(result['books'][name][0]['top_complete_case_return'])

    def test_no_nav_costs_or_significance_even_when_every_chain_is_complete(self):
        result = run_complete_study(fixture(), 99); validate_complete_summary(result)
        self.assertEqual(result['data_kind'], 'synthetic')
        forbidden = {'total_return', 'annualized_return', 'sharpe_zero_rf', 'mean_ci', 'cost_proxy', 'traded_notional_proxy'}
        def inspect(value):
            if isinstance(value, dict):
                self.assertFalse(forbidden & value.keys())
                for v in value.values(): inspect(v)
            elif isinstance(value, list):
                for v in value: inspect(v)
        inspect(result)
        self.assertFalse(result['quality']['promotion_allowed'])
        self.assertFalse(result['quality']['portfolio_performance_reported'])

    def test_pairwise_differences_use_only_jointly_observed_months(self):
        data = fixture(); data.forward[0, :13] = np.nan; bind(data)
        result = run_complete_study(data, 99)
        for comparison in result['inference']['all']['comparisons']:
            a, b = comparison['candidates']; values = []
            for x, y in zip(result['books'][a], result['books'][b]):
                x, y = x['top_complete_case_return'], y['top_complete_case_return']
                if x is not None and y is not None: values.append(x-y)
            self.assertEqual(comparison['observed_periods'], len(values))
            self.assertAlmostEqual(comparison['mean'], sum(values)/len(values))

    def test_ties_and_permutation_preserve_conditional_weighted_mean(self):
        weights = np.full(10, .1); returns = np.r_[np.arange(9)/100, np.nan]
        p = protocol(99); available = np.isfinite(returns)
        a = group_observation(weights, returns, available, p, True)
        b = group_observation(weights[::-1], returns[::-1], available[::-1], p, True)
        self.assertAlmostEqual(a['mean'], .04); self.assertAlmostEqual(a['observed_weight'], .9)
        self.assertAlmostEqual(a['mean'], b['mean'])
        self.assertIsNone(group_observation(weights, returns, available, p, False)['mean'])

    def test_complete_case_cannot_bypass_input_integrity(self):
        data = fixture(); data.forward[0, 0] += .1
        with self.assertRaisesRegex(ValueError, 'matrices changed'): run_complete_study(data, 99)

    def test_library_rejects_promoted_scope_and_fabricated_coverage(self):
        report = run_complete_study(fixture(), 99)
        for field, value in [('promotion_allowed', True), ('portfolio_performance_reported', True),
                             ('evaluated_months', 19), ('missing_stock_months', -1), ('scheduled_months', True),
                             ('outcome_fraction', .5), ('insufficient_signal_months', ['2020-01-31'])]:
            bad = copy.deepcopy(report); bad['quality'][field] = value
            with self.assertRaises(ValueError): validate_complete_summary(bad)
        bad = copy.deepcopy(report); bad['summary']['all']['ideal']['rank_ic']['total_return'] = .5
        with self.assertRaises(ValueError): validate_complete_summary(bad)


class CompleteCaseSourceTests(unittest.TestCase):
    def setUp(self):
        self.helper = sources.QuoteSourceTests(); self.helper.setUp(); self.addCleanup(self.helper.doCleanups)
        self.root = self.helper.root

    def call(self, args):
        out = io.StringIO(); err = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err): code = main(args)
        self.assertEqual(code, 0, err.getvalue())
        return json.loads(out.getvalue())

    def test_cli_replay_cache_and_snapshot_preserve_conditional_evidence(self):
        source, context, _ = self.helper.source()
        before = {p: file_digest(p) for p in self.root.rglob('*') if p.is_file()}
        store = BoundedStore(self.root/'store'); cards = {'sources': [], 'factors': []}
        options = ['--qlib-zip', str(source), '--context-root', str(context)]
        with patch('digalpha.network.build_opener', side_effect=AssertionError('No network')):
            out = self.call(['--store', str(store.root), 'china-complete-study', *options, '--bootstrap-repeats', '99'])
            report = Path(out['saved']['json']); payload = json.loads(report.read_text(encoding='utf-8'))
            self.assertGreater(payload['quality']['evaluated_months'], 0)
            replay = self.call(['china-complete-replay', str(report), *options])
            self.assertEqual(replay['status'], 'matched')
        self.assertEqual(before, {p: file_digest(p) for p in before})
        self.assertIn('完整样本因子评估', Path(out['saved']['html']).read_text(encoding='utf-8'))
        full = build_library(store, cards)
        self.assertEqual(full['outcome_counts'], {'historical_proxy_unconfirmed': 12})
        for _ in range(2): self.assertEqual(full, {k: v for k, v in build_library_cached(store, cards).items() if k != 'cache_stats'})
        export_snapshot(store, self.root/'snapshot.zip')
        restored = restore_snapshot(self.root/'snapshot.zip', self.root/'restored')
        self.assertEqual(full, build_library(BoundedStore(Path(restored['destination'])), cards))
        payload['quality']['portfolio_performance_reported'] = True
        report.write_text(json.dumps(payload), encoding='utf-8')
        with self.assertRaises(ValueError): build_library_cached(store, cards)

    def test_source_gap_is_local_and_never_converted_to_zero_return(self):
        source, context, _ = self.helper.source(); data = load_native_inputs(source, context)
        # Read-only native loading retains the complete period chronology.
        frame = pd.read_csv(context/RETURN_FILE, index_col=0)
        frame.loc[frame.index[0], data.dates[0]['entry']] = np.nan
        frame.to_csv(context/RETURN_FILE)
        altered = load_native_inputs(source, context)
        self.assertTrue(np.isnan(altered.forward[0, 0]))
        result = run_complete_study(altered, 99)
        self.assertEqual(result['dates'][0]['missing_outcomes'], 1)
        self.assertEqual(result['dates'][0]['complete_outcomes'], 39)
        self.assertEqual(result['dates'][0]['status'], 'insufficient_complete_outcomes')
        self.assertGreater(result['quality']['evaluated_months'], 0)


if __name__ == '__main__': unittest.main()
