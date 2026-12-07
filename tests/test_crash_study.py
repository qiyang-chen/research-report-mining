import copy
import io
import tarfile
import unittest
import tempfile
import json
from pathlib import Path
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

from digalpha.crash_data import ALLOWED_FILES, LimitedReader, parse_deciles, parse_momentum_archive
from digalpha.crash_study import (CrashConfig, crash_specs, expanding_mean_forecast,
    prepare_crash_weights, run_crash_study, spread_cost_proxy)
from digalpha.report import render_report
from digalpha.crash_replay import verify_crash_record
from digalpha.crash_benchmark import benchmark_crash_regression
from digalpha.cli import main
from digalpha.library import build_library
from digalpha.factors import catalog
from digalpha.storage import BoundedStore


def fixture():
    rng = np.random.default_rng(4802)
    index = pd.period_range('1950-01', periods=480, freq='M')
    y = pd.DataFrame(rng.normal(.006, .05, (len(index), 2)), index=index, columns=['all_firms', 'nyse'])
    market = rng.normal(0, .3, len(index))
    features = {g: pd.DataFrame({'market_24m': market, 'market_variance': np.exp(rng.normal(-9, 1, len(index))),
                'momentum_variance': np.exp(rng.normal(-8, .6, len(index)))}, index=index) for g in y}
    config = CrashConfig('1962-01', '1980-01', bootstrap_repeats=99)
    return y, features, config


def rows(dates, unassigned=False):
    lines = []
    for d in dates:
        if unassigned:
            lines.append(f'{d} . .01 100 1')
        lines.extend(f'{d} {i} {i/1000} 100 {i+10}' for i in range(1, 11))
    return ('\n'.join(lines) + '\n').encode()


class AuthorSourceTests(unittest.TestCase):
    def test_units_decile_order_and_unassigned_rows(self):
        frame = parse_deciles(io.BytesIO(rows(['20000103', '20000104'], True)), 'd')
        self.assertEqual(frame.attrs['excluded_unassigned_decile_rows'], 2)
        self.assertAlmostEqual(frame.iloc[0, -1] - frame.iloc[0, 0], .009)
        self.assertEqual(frame.columns.tolist(), [f'D{i}' for i in range(1, 11)])
        for content in (rows(['20000103', '20000103']), rows(['20000103']).replace(b' 2 ', b' 1 ', 1),
                        rows(['20000103']).replace(b'0.001', b'nan'), rows(['20000103']).replace(b'0.001', b'-1')):
            with self.assertRaises(ValueError):
                parse_deciles(io.BytesIO(content), 'd')

    def test_chunk_boundary_does_not_split_a_decile_group(self):
        dates = pd.bdate_range('2000-01-03', periods=2005).strftime('%Y%m%d')
        result = parse_deciles(io.BytesIO(rows(dates, True)), 'd')
        self.assertEqual(result.shape, (2005, 10))
        self.assertEqual(result.attrs['excluded_unassigned_decile_rows'], 2005)

    def test_month_ends_can_be_last_trading_day_but_calendar_must_be_complete(self):
        frame = parse_deciles(io.BytesIO(rows(['20000131', '20000229', '20000331'])), 'm')
        self.assertEqual(str(frame.index[-1]), '2000-03')
        parse_deciles(io.BytesIO(rows(['20000428', '20000531'])), 'm')
        with self.assertRaises(ValueError):
            parse_deciles(io.BytesIO(rows(['20000131', '20000331'])), 'm')

    def archive(self, extra=None):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode='w:gz') as t:
            for name in sorted(ALLOWED_FILES):
                raw = rows(['20000131'])
                info = tarfile.TarInfo(name); info.size = len(raw)
                t.addfile(info, io.BytesIO(raw))
            if extra:
                info = tarfile.TarInfo(extra); info.size = 1
                t.addfile(info, io.BytesIO(b'x'))
        return buf.getvalue()

    def test_streaming_archive_and_no_extract_paths(self):
        frames, sizes = parse_momentum_archive(self.archive())
        self.assertEqual(len(frames), 4)
        self.assertEqual(len(sizes), 12)
        for name in ('../unexpected', 'd_m_pt_tot.txt'):
            with self.assertRaises(ValueError):
                parse_momentum_archive(self.archive(name))
        with self.assertRaises(ValueError):
            LimitedReader(io.BytesIO(b'12345'), 4).read(20)


class CrashStudyTests(unittest.TestCase):
    def test_incremental_regression_matches_independent_refits(self):
        rng = np.random.default_rng(120)
        x = np.r_[np.full(15, np.nan), np.zeros(130), rng.normal(2, .4, 300)]
        y = rng.normal(.005, .03, len(x))
        for lag in (1, 2):
            pred, trace = expanding_mean_forecast(y, x, lag)
            for t in range(135 + lag, len(x)):
                known = np.arange(len(x)) <= t - lag
                known &= np.isfinite(x)
                xx = np.column_stack([np.ones(known.sum()), x[known]])
                coef = np.linalg.lstsq(xx, y[known], rcond=None)[0]
                self.assertAlmostEqual(pred[t], np.array([1, x[t]]) @ coef, places=11)
                self.assertEqual(trace['fit_months'][t], known.sum())

    def test_future_outcomes_features_do_not_change_prior_weights_or_scale(self):
        y, f, c = fixture()
        first = prepare_crash_weights(y, f, c)
        cut = y.index.get_loc('1983-04')
        changed_y, changed_f = y.copy(), copy.deepcopy(f)
        changed_y.iloc[cut:] *= -2
        for frame in changed_f.values():
            frame.iloc[cut:] *= 5
        second = prepare_crash_weights(changed_y, changed_f, c)
        self.assertEqual(first[3], second[3])
        for name, spec in crash_specs().items():
            stop = cut + spec['information_lag_months']
            np.testing.assert_array_equal(first[2][name][:stop], second[2][name][:stop])

    def test_prefix_fit_scale_weights_identical(self):
        y, f, c = fixture()
        full = prepare_crash_weights(y, f, c)
        prefix = prepare_crash_weights(y.iloc[:-24], {g: v.iloc[:-24] for g, v in f.items()}, c)
        self.assertEqual(full[3], prefix[3])
        for name in full[2]:
            np.testing.assert_array_equal(full[2][name][:-24], prefix[2][name])

    def test_caps_and_same_normalizer_before_clipping(self):
        y, f, c = fixture()
        train, test, weights, constants, _ = prepare_crash_weights(y, f, c)
        self.assertEqual(len(weights), 12)
        for group in y:
            signed, positive = group+'.dynamic_signed_lag2', group+'.dynamic_nonnegative_lag2'
            self.assertEqual(constants[signed], constants[positive])
            np.testing.assert_array_equal(np.maximum(weights[signed], 0), weights[positive])
        self.assertTrue(all(np.abs(w[train | test]).max() <= 2 for w in weights.values()))

    def test_two_leg_turnover_and_reversal_costs(self):
        g, n, t, trade, borrow = spread_cost_proxy([.1, -.1, .2], [1., -1., 0.], 10, 120)
        np.testing.assert_array_equal(t, [2, 4, 2])
        np.testing.assert_allclose(n, g - np.array([.002, .004, .002]) - [.001, .001, 0])
        _, _, t, _, _ = spread_cost_proxy([.1, .1], [-1, -2])
        np.testing.assert_array_equal(t, [2, 6])

    def test_missing_features_no_filling(self):
        y, f, c = fixture()
        f['all_firms'].iloc[150, 1] = np.nan
        with self.assertRaisesRegex(ValueError, 'leading'):
            prepare_crash_weights(y, f, c)

    def test_full_family_and_honest_historical_report(self):
        y, f, c = fixture()
        result = run_crash_study(y, f, c)
        self.assertEqual(len(result['comparisons']), 12)
        self.assertEqual(set(result['block_sensitivity']), {'1', '3', '6'})
        self.assertEqual(result['primary_comparison'], ['all_firms.dynamic_signed_lag2', 'all_firms.inverse_vol_lag2'])
        self.assertEqual(len(result['evaluation_months']), 120)
        for name, book in result['books'].items():
            self.assertEqual(book['cost_proxy_adjusted']['months'], 120)
            self.assertEqual(len(book['monthly']['multiplier']), 120)
            self.assertNotIn('annual_return', book['cost_proxy_adjusted'])
        page = render_report(result)
        self.assertIn('历史复现', page)
        self.assertNotIn('Holdout net NAV', page)

    def test_offline_replay_and_tampering(self):
        y, f, c = fixture()
        record = run_crash_study(y, f, c)
        result = verify_crash_record(record)
        self.assertEqual(result['metric_groups_verified'], 60)
        self.assertEqual(result['paired_intervals_verified'], 36)
        for mutate in (
            lambda r: r['books']['all_firms.static']['monthly']['cost_proxy_adjusted'].__setitem__(0, 9.),
            lambda r: r['monthly_fit_audit']['all_firms.lag2']['forecast'].__setitem__(0, 9.),
            lambda r: r['books']['nyse.dynamic_signed_lag2']['cost_scenarios']['stress'].__setitem__('worst_month', -9.),
            lambda r: r['block_sensitivity']['3']['comparisons'][0]['paired_sharpe_difference'].__setitem__('difference', 9.),
            lambda r: r['evaluation_months'].__setitem__(1, r['evaluation_months'][0]),
        ):
            changed = copy.deepcopy(record); mutate(changed)
            with self.assertRaises(ValueError):
                verify_crash_record(changed)

    def test_small_bounded_regression_benchmark_agrees(self):
        result = benchmark_crash_regression(240, 1)
        self.assertLess(result['max_forecast_absolute_error'], 1e-12)
        self.assertGreater(result['speedup'], 0)

    def test_cli_replay_and_library_retain_published_sample_scope(self):
        y, f, c = fixture()
        record = run_crash_study(y, f, c)
        record['run_id'] = 'run-crash-fixture'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'run-crash-fixture.json'
            path.write_text(json.dumps(record), encoding='utf-8')
            path.with_suffix('.html').write_text('<html>Original study fixture</html>', encoding='utf-8')
            with redirect_stdout(io.StringIO()) as output:
                result = main(['--store', directory, 'verify-study', str(path)])
            self.assertEqual(result, 0)
            self.assertEqual(json.loads(output.getvalue())['paired_intervals_verified'], 36)
            library = build_library(BoundedStore(Path(directory)), catalog())
            items = [e for e in library['entries'] if e['namespace'] == 'published_momentum.crash_overlay']
            self.assertEqual(len(items), 12)
            self.assertTrue(all(e['evidence'][0]['phase'] == 'retrospective_published_sample' for e in items))


if __name__ == '__main__':
    unittest.main()
