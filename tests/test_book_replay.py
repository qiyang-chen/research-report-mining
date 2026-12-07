import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from digalpha.book_replay import verify_book_record
from digalpha.calendar_study import CalendarStudyConfig, run_calendar_study
from digalpha.data import synthetic_panel
from digalpha.path_study import PathStudyConfig, run_path_study
from digalpha.replay import replay_report
from digalpha.report import render_report
from digalpha.statistics import simultaneous_mean_bands


class BookReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        panel = synthetic_panel(2100, 12, seed=119)
        rng = np.random.default_rng(7)
        factors = pd.DataFrame(rng.normal(0, .008, (2100, 4)), index=panel.close.index, columns=['Mkt-RF', 'SMB', 'HML', 'RF'])
        factors['RF'] = .0001
        cls.calendar = run_calendar_study(panel, factors, CalendarStudyConfig(holdout_start='2025-01-01', bootstrap_repeats=99))
        cls.path = run_path_study(panel, factors['RF'], PathStudyConfig(holdout_start='2025-01-01', bootstrap_repeats=99))

    def test_both_studies_replay_original_intervals_and_expose_limits(self):
        for record in (self.calendar, self.path):
            with patch('digalpha.network.request_bytes', side_effect=AssertionError('offline only')):
                r = verify_book_record(record, repeats=99)
            self.assertEqual(r['complete_books'], record['candidate_count'])
            self.assertEqual(r['summary_metric_fields_verified'], 10 * record['candidate_count'])
            self.assertEqual(r['paired_comparisons_verified'], 8 if record is self.path else 12)
            self.assertEqual(set(r['block_sensitivity']), {'1', '3', '6'})
            self.assertFalse(r['is_new_market_validation'])
            self.assertIn('daily_close_max_drawdown', r['not_reconstructed'])
            self.assertFalse(r['ic_replay']['raw_signal_label_correlations_recomputed'])
            html = render_report(r)
            self.assertIn('没有重建的内容', html); self.assertIn('固定区块敏感性', html)

    def test_changed_accounting_cells_are_detected(self):
        name = self.path['primary_comparison']
        for field in ('net_return', 'excess_return', 'asset_pnl', 'ending_nav', 'turnover', 'transaction_cost'):
            bad = copy.deepcopy(self.path)
            bad['books'][name]['periods'][0][field] += .001
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'Replay numeric mismatch'):
                verify_book_record(bad, repeats=99)

    def test_nonfinite_bool_negative_cost_and_net_gross_are_rejected(self):
        name = self.path['primary_comparison']
        for field, value in [('net_return', float('nan')), ('ending_nav', True), ('stock_borrow_cost', -.1), ('target_net', 99)]:
            bad = copy.deepcopy(self.path); bad['books'][name]['periods'][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_book_record(bad, repeats=99)

    def test_discontinuous_or_truncated_calendar_is_rejected(self):
        name = self.path['primary_comparison']
        for change in ('discontinuity', 'truncated'):
            bad = copy.deepcopy(self.path)
            periods = bad['books'][name]['periods']
            if change == 'discontinuity':
                periods[1]['entry_date'] = periods[0]['entry_date']
            else:
                periods.pop()
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify_book_record(bad, repeats=99)

    def test_common_market_mismatch_detected_even_with_adjusted_regression_summary(self):
        bad = copy.deepcopy(self.path); b = bad['books'][bad['primary_comparison']]
        for p in b['periods']:
            p['market_return'] += .01
        b['metrics']['descriptive_annual_market_alpha'] -= b['metrics']['realized_market_beta'] * .12
        with self.assertRaisesRegex(ValueError, 'common_market_return'):
            verify_book_record(bad, repeats=99)

    def test_summary_and_original_interval_corruption_are_detected(self):
        bad = copy.deepcopy(self.path); b = bad['books'][bad['primary_comparison']]
        b['metrics']['annual_return'] += .01
        with self.assertRaisesRegex(ValueError, 'monthly_metrics'):
            verify_book_record(bad, repeats=99)
        bad = copy.deepcopy(self.path)
        bad['comparisons'][0]['paired_sharpe_difference']['pointwise_high_95'] += .1
        with self.assertRaisesRegex(ValueError, 'contrast'):
            verify_book_record(bad, repeats=99)

    def test_missing_or_extra_comparison_cannot_silently_change_family(self):
        for change in ('contrast', 'book_band', 'excluded'):
            bad = copy.deepcopy(self.path)
            if change == 'contrast':
                bad['comparisons'].pop()
            elif change == 'book_band':
                bad['books'][bad['reference']]['paired_sharpe_difference'] = bad['comparisons'][0]['paired_sharpe_difference']
            else:
                bad['inference']['excluded_pairs'].append(['made_up', bad['reference']])
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify_book_record(bad, repeats=99)

    def test_base_cost_snapshot_and_protocol_are_compared(self):
        # Deepcopy preserves the shared in-memory reference in generated records;
        # JSON round-trip creates the actual saved-report structure.
        bad = json.loads(json.dumps(self.path))
        bad['cost_scenarios']['base'][bad['reference']]['metrics']['total_return'] += .1
        with self.assertRaisesRegex(ValueError, 'base_cost_snapshot'):
            verify_book_record(bad, repeats=99)
        bad = copy.deepcopy(self.path); bad['study_protocol']['base_costs']['cost_bps'] += 1
        with self.assertRaisesRegex(ValueError, 'protocol_base_costs'):
            verify_book_record(bad, repeats=99)

    def test_saved_ic_mean_and_excluded_columns_are_verified(self):
        bad = copy.deepcopy(self.path); name = bad['primary_comparison']
        bad['books'][name]['target_weight_rank_ic']['mean_over_valid_periods'] += .1
        with self.assertRaisesRegex(ValueError, 'ic_mean'):
            verify_book_record(bad, repeats=99)
        # A valid incomplete IC column stays missing and is explicitly excluded.
        record = copy.deepcopy(self.path)
        detail = record['books'][name]['target_weight_rank_ic']
        detail['period_values'][0] = None; detail['valid_periods'] -= 1
        detail['mean_over_valid_periods'] = float(np.mean(detail['period_values'][1:]))
        bands = simultaneous_mean_bands(np.asarray([b['target_weight_rank_ic']['period_values'] for b in record['books'].values()], dtype=float).T, repeats=99)
        record['ic_inference'] = {k: v for k, v in bands.items() if k != 'bands'}
        for b, band in zip(record['books'].values(), bands['bands']):
            b['target_weight_rank_ic']['joint_band'] = band
        result = verify_book_record(record, repeats=99)
        self.assertIn(name, result['ic_replay']['excluded_books'])

    def test_failure_prefix_checks_do_not_invent_full_horizon_metrics(self):
        record = copy.deepcopy(self.calendar)
        ref = record['reference']; name = record['primary_comparison']
        book = record['books'][name]
        book['periods'] = book['periods'][:2]; book['metrics'] = None
        failure_date = record['books'][ref]['periods'][2]['entry_date']
        book['status'] = 'failed_bankruptcy'
        book['failure'] = {'reason':'bankruptcy', 'date':failure_date, 'terminal_nav':-.1, 'completed_periods_before_failure':2}
        book.pop('paired_sharpe_difference')
        record['books'] = {key: record['books'][key] for key in (ref, name)}
        record['candidate_definitions'] = {key: record['candidate_definitions'][key] for key in (ref, name)}
        for b in record['books'].values():
            b.pop('rank_ic')
        record['candidate_count'] = 2; record['failed_books'] = [name]
        record['positive_joint_sharpe_comparisons'] = []
        record['inference'] = {'status':'no_complete_reference_or_comparisons'}
        result = verify_book_record(record, repeats=99)
        self.assertEqual(result['failed_books_checked'], [name])
        self.assertEqual(result['complete_books'], 1)
        self.assertEqual(result['paired_comparisons_verified'], 0)
        for field, value in [('completed_periods_before_failure', 3), ('terminal_nav', 1), ('date',record['last_exit'])]:
            bad = copy.deepcopy(record); bad['books'][name]['failure'][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_book_record(bad, repeats=99)

    def test_daily_summary_only_gets_bounds_not_false_reconstruction_claim(self):
        bad = copy.deepcopy(self.path)
        bad['books'][bad['reference']]['metrics']['daily_close_max_drawdown'] = 0
        with self.assertRaisesRegex(ValueError, 'Daily risk summary'):
            verify_book_record(bad, repeats=99)
        plausible = copy.deepcopy(self.path)
        plausible['books'][plausible['reference']]['metrics']['daily_close_max_drawdown'] = -.99
        result = verify_book_record(plausible, repeats=99)
        self.assertIn('daily_close_max_drawdown', result['not_reconstructed'])

    def test_bounded_file_replay_and_json_integrity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, 'record.json')
            payload = json.dumps(self.path).encode()
            path.write_bytes(payload)
            result = replay_report(path, repeats=99)
            self.assertEqual(result['source_report_sha256'], hashlib.sha256(payload).hexdigest())
            for text in ('{"kind":"x","kind":"y"}', '{"x":NaN}', '{"kind":"momentum_path_study"}', '{"kind":"failed_beta_study"}'):
                path.write_text(text)
                with self.subTest(text=text), self.assertRaises(ValueError):
                    replay_report(path, repeats=99)
            path.write_bytes(b' ' * (2 * 1024**2 + 1))
            with self.assertRaisesRegex(ValueError, '2 MiB'):
                replay_report(path, repeats=99)


if __name__ == '__main__':
    unittest.main()
