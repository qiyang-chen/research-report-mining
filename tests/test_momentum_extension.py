import copy
import io
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from digalpha.cli import main
from digalpha.crash_study import prepare_crash_weights
from digalpha.momentum_audit import reconcile_legs
from digalpha.momentum_monthly import MOMENTUM_COLUMNS, RISK_GROUPS, monthly_risk_inputs, parse_monthly_momentum
from digalpha.momentum_extension import (extension_config, extension_pairs, extension_specs,
    pack_extension_inputs, run_momentum_extension)
from digalpha.momentum_replay import verify_momentum_extension
from digalpha.report import render_report


def inputs():
    rng = np.random.default_rng(104)
    index = pd.period_range('1927-01', '2026-09', freq='M')
    y = pd.Series(rng.normal(.006, .05, len(index)), index=index)
    state = pd.Series(rng.normal(.1, .3, len(index)), index=index)
    state.iloc[:23] = np.nan
    market_var = pd.Series(np.exp(rng.normal(-9, .6, len(index))), index=index)
    market_var.iloc[:5] = np.nan
    features = {group: pd.DataFrame({'market_24m': state, 'market_variance': market_var,
        'momentum_variance': y.rolling(window).var(ddof=1)}) for group, window in zip(RISK_GROUPS, (6, 12))}
    return y, features


class MonthlyMomentumDataTests(unittest.TestCase):
    def archive(self, rows):
        header = ',' + ','.join(MOMENTUM_COLUMNS) + '\n'
        text = 'notes\nValue Weight Returns -- Monthly\n' + header + rows + '\n\nEqual Weight Returns -- Monthly\n' + header + '192701,' + ','.join(['99'] * 10)
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, 'w') as archive:
            archive.writestr('momentum.csv', text)
        return stream.getvalue()

    def test_correct_section_decimal_units_and_complete_calendar(self):
        row = ','.join(str(i) for i in range(10))
        result = parse_monthly_momentum(self.archive('192701,'+row+'\n192702,'+row))
        self.assertEqual(result.shape, (2, 10))
        self.assertEqual(result.iloc[0, -1], .09)
        for rows in ('192701,'+row+'\n192703,'+row, '192701,'+row+'\n192701,'+row,
                     '192701,'+row.replace('0,', '-99.99,', 1)):
            with self.assertRaises(ValueError):
                parse_monthly_momentum(self.archive(rows))

    def test_risk_comes_from_monthly_outcomes_and_market_calendar_is_exact(self):
        rng = np.random.default_rng(8)
        dates = pd.bdate_range('2000-01-03', '2002-12-31')
        index = pd.period_range('2000-01', '2002-12', freq='M')
        legs = pd.DataFrame(rng.normal(.01, .04, (36, 10)), index=index, columns=[f'D{i}' for i in range(1, 11)])
        market = pd.DataFrame({'Mkt-RF': rng.normal(0, .01, len(dates)), 'RF': .0001}, index=dates)
        spread, features = monthly_risk_inputs(legs, market)
        for group, window in zip(RISK_GROUPS, (6, 12)):
            np.testing.assert_allclose(features[group]['momentum_variance'], spread.rolling(window).var(ddof=1), equal_nan=True)
        with self.assertRaises(ValueError):
            monthly_risk_inputs(legs, market.loc['2000-02':])

    def test_conservative_precision_bounds_and_unexplained_gap(self):
        dates = pd.bdate_range('2000-01-03', '2000-02-29')
        daily = pd.DataFrame({'D1': np.sin(np.arange(len(dates))) / 100}, index=dates)
        truth = (1 + daily).groupby(dates.to_period('M')).prod() - 1
        rounded = reconcile_legs(daily.round(5), truth.round(5))
        self.assertEqual(rounded['leg_months_beyond_conservative_precision_bounds'], 0)
        changed = truth.copy(); changed.iloc[0] += .02
        mismatch = reconcile_legs(daily.round(5), changed.round(5))
        self.assertEqual(mismatch['leg_months_beyond_conservative_precision_bounds'], 1)
        self.assertGreater(mismatch['max_gap_beyond_precision_bounds'], .019)


class MonthlyMomentumStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.y, cls.features = inputs()
        cls.record = run_momentum_extension(cls.y, cls.features, repeats=99)

    def test_fixed_windows_no_duplicate_static_and_joint_family(self):
        self.assertEqual(len(extension_specs()), 11)
        self.assertEqual(len(extension_pairs()), 14)
        self.assertEqual(len(set(extension_pairs())), 14)
        self.assertEqual(len(self.record['evaluation_months']), 117)
        self.assertEqual(self.record['historical_bridge']['months'], 324)
        self.assertEqual(self.record['config']['calibration_end'], '1990-01')
        self.assertEqual(set(self.record['block_sensitivity']), {'1', '3', '6'})
        self.assertLess(len(json.dumps(self.record).encode()), 2 * 1024**2)
        self.assertIn('不是原论文日方差复现', render_report(self.record))

    def test_scale_freezes_at_1989_not_evaluation_boundary(self):
        c = extension_config(99)
        monthly = pd.DataFrame({g: self.y for g in RISK_GROUPS})
        original = prepare_crash_weights(monthly, self.features, c, groups=RISK_GROUPS)
        changed = monthly.copy(); changed.loc['1990-01':] *= -3
        result = prepare_crash_weights(changed, self.features, c, groups=RISK_GROUPS)
        self.assertEqual(original[3], result[3])
        start = self.y.index.get_loc('1990-01')
        for name in original[2]:
            lag = 1 if name.endswith('lag1') else 2
            np.testing.assert_array_equal(original[2][name][:start+lag], result[2][name][:start+lag])

    def test_future_labels_and_risk_do_not_change_prior_weights(self):
        c = extension_config(99)
        m = pd.DataFrame({g: self.y for g in RISK_GROUPS})
        original = prepare_crash_weights(m, self.features, c, groups=RISK_GROUPS)
        cutoff = self.y.index.get_loc('2021-06')
        changed_y, changed_f = m.copy(), copy.deepcopy(self.features)
        changed_y.iloc[cutoff:] *= -2
        for frame in changed_f.values():
            frame.iloc[cutoff:] *= 3
        changed = prepare_crash_weights(changed_y, changed_f, c, groups=RISK_GROUPS)
        for name in original[2]:
            lag = 1 if name.endswith('lag1') else 2
            np.testing.assert_array_equal(original[2][name][:cutoff+lag], changed[2][name][:cutoff+lag])
        prefix = prepare_crash_weights(m.iloc[:-12], {g: f.iloc[:-12] for g, f in self.features.items()}, c, groups=RISK_GROUPS)
        self.assertEqual(original[3], prefix[3])
        for name in original[2]:
            np.testing.assert_array_equal(original[2][name][:-12], prefix[2][name])

    def test_full_refit_replay_and_model_tampering(self):
        verified = verify_momentum_extension(self.record)
        self.assertEqual(verified['metric_groups_verified'], 121)
        self.assertEqual(verified['paired_intervals_verified'], 42)
        for mutate in (
            lambda r: r['books']['monthly6.dynamic_signed_lag2'].__setitem__('calibration_scale', 99),
            lambda r: r['input_trace']['variance6'].__setitem__(100, 99),
            lambda r: r['historical_bridge']['books']['static']['gross'].__setitem__('excess_sharpe', 99),
            lambda r: r['books']['static']['monthly']['cost_proxy_adjusted'].__setitem__(0, 99),
            lambda r: r['config'].__setitem__('calibration_end', '2017-01'),
        ):
            changed = copy.deepcopy(self.record); mutate(changed)
            with self.assertRaises(ValueError):
                verify_momentum_extension(changed)

    def test_packed_inputs_reject_infinity(self):
        f = copy.deepcopy(self.features); f['monthly6'].iloc[100, 1] = np.inf
        with self.assertRaises(ValueError):
            pack_extension_inputs(self.y, f)

    def test_command_preregisters_full_rules_and_replay_dispatch(self):
        identity = {'research_domain': 'us_equity', 'source_scope': 'synthetic_extension_fixture'}
        with tempfile.TemporaryDirectory() as directory:
            with patch('digalpha.cli.fetch_monthly_momentum_inputs', return_value=(self.y, self.features, identity)), redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main(['--store', directory, 'momentum-extension', '--bootstrap-repeats', '99']), 0)
            result = json.loads(out.getvalue())
            plans = list(Path(directory).glob('plan-*.json'))
            self.assertEqual(len(plans), 1)
            plan = json.loads(plans[0].read_text(encoding='utf-8'))
            self.assertEqual(plan['config']['calibration_end'], '1990-01')
            self.assertEqual(len(plan['config']['protocol']['paired_contrasts']), 14)
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main(['--store', directory, 'verify-study', result['json']]), 0)
            self.assertEqual(json.loads(out.getvalue())['paired_intervals_verified'], 42)


if __name__ == '__main__':
    unittest.main()
