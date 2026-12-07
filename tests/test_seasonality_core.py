"""Calendar-lag, bounded-source and funded-accounting invariants."""
import io
import unittest
import zipfile
from unittest.mock import patch

import numpy as np
import pandas as pd

from digalpha.monthly_ledger import monthly_book
from digalpha.seasonality_data import (FACTOR_COLUMNS, fetch_seasonality_inputs,
                                      parse_monthly_industry, validate_monthly)
from digalpha.seasonality_reference import direct_targets
from digalpha.seasonality_signals import NAMES, seasonal_targets


def archive(text, *, extra_member=False):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', zipfile.ZIP_DEFLATED) as zipped:
        zipped.writestr('monthly.csv', text)
        if extra_member:
            zipped.writestr('unexpected.csv', 'extra')
    return stream.getvalue()


def industry_text(months=600):
    names = [f'Industry{i:02d}' for i in range(49)]
    header = ',' + ','.join(names)
    values = ','.join(str(i-20) for i in range(49))
    dates = pd.period_range('1969-07', periods=months, freq='M')
    rows = '\n'.join(m.strftime('%Y%m') + ',' + values for m in dates)
    return ('Preamble\nAverage Value Weighted Returns -- Monthly\n' + header
            + '\n196906,' + ','.join(['-99.99']*49) + '\n' + rows
            + '\n\nAverage Equal Weighted Returns -- Monthly\n' + header
            + '\n196907,' + ','.join(['99']*49)
            + '\n\nAverage Value Weighted Returns -- Annual\n,ignore\n1969,999999\n')


def factor_text(columns, months=600):
    dates = pd.period_range('1969-07', periods=months, freq='M')
    values = ','.join('0.2' if c == 'RF' else '1.5' for c in columns)
    return ',' + ','.join(columns) + '\n' + '\n'.join(
        m.strftime('%Y%m') + ',' + values for m in dates) + '\n\nAnnual\n'


def monthly_fixture(months=600):
    a = np.random.default_rng(451).normal(.005, .04, (months, 54))
    a[:, -2] = .002
    return pd.DataFrame(a, columns=[f'Industry{i:02d}' for i in range(49)] + list(FACTOR_COLUMNS),
                        index=pd.period_range('1969-07', periods=months, freq='M'))


class SeasonalitySourceTests(unittest.TestCase):
    def test_monthly_value_weighted_section_units_and_fixed_start(self):
        frame = parse_monthly_industry(archive(industry_text()))
        self.assertEqual(frame.shape, (600, 49))
        self.assertEqual(str(frame.index[0]), '1969-07')
        np.testing.assert_array_equal(frame.iloc[0].to_numpy(), np.arange(-20, 29)/100)
        self.assertTrue(np.isfinite(frame.to_numpy()).all())
        self.assertEqual(tuple(frame.columns), tuple(f'Industry{i:02d}' for i in range(49)))

    def test_three_bounded_monthly_requests_and_calendar_mismatch(self):
        payloads = [archive(industry_text()), archive(factor_text(FACTOR_COLUMNS[:4])),
                    archive(factor_text(('Mom',)))]
        with patch('digalpha.seasonality_data.request_bytes', side_effect=payloads) as request:
            frame, identity = fetch_seasonality_inputs()
        self.assertEqual(frame.shape, (600, 54))
        self.assertEqual(tuple(frame.columns[-5:]), FACTOR_COLUMNS)
        self.assertEqual(request.call_count, 3)
        self.assertTrue(all(call.kwargs['max_bytes'] == 2*1024**2 for call in request.call_args_list))
        self.assertTrue(all('daily' not in call.args[0].lower() for call in request.call_args_list))
        self.assertFalse(identity['raw_data_retained'])
        self.assertEqual(identity['download_bytes'], sum(map(len, payloads)))
        np.testing.assert_array_equal(frame['RF'].to_numpy(), np.full(600, .002))
        with patch('digalpha.seasonality_data.request_bytes', side_effect=payloads[:2] + [archive(factor_text(('Mom',), 599))]):
            with self.assertRaisesRegex(ValueError, 'calendars disagree'):
                fetch_seasonality_inputs()

    def test_resource_section_and_order_boundaries(self):
        text = industry_text(2)
        bad = [b'x'*(2*1024**2+1), archive('x'*(4*1024**2+1)),
               archive(text, extra_member=True), archive('x'*(64*1024+1)+'\n'+text),
               archive(text.replace('Average Value Weighted Returns -- Monthly', 'Daily', 1)),
               archive(text.replace('Industry48', 'Industry47')),
               archive(text.replace('196908,', '196907,')), archive(industry_text(1201))]
        for number, payload in enumerate(bad):
            with self.subTest(number=number), self.assertRaises(ValueError):
                parse_monthly_industry(payload)

    def test_complete_input_contract_rejects_holes_sentinels_and_invalid_returns(self):
        frame = monthly_fixture()
        self.assertIs(validate_monthly(frame), frame)
        variants = [frame.iloc[1:], frame.drop(frame.index[10]), frame.iloc[::-1],
                    frame.rename(columns={'Mom': 'Wrong'}), frame.iloc[:, :-1],
                    pd.DataFrame(frame.to_numpy(), columns=frame.columns,
                                 index=pd.period_range('1969-08', periods=600, freq='M'))]
        for column, value in ((0, np.nan), (1, np.inf), (2, -1), (-2, -1)):
            bad = frame.copy(); bad.iloc[10, column] = value; variants.append(bad)
        for number, bad in enumerate(variants):
            with self.subTest(number=number), self.assertRaises(ValueError):
                validate_monthly(bad)
        missing = parse_monthly_industry(archive(industry_text().replace('196907,-20', '196907,-99.99', 1)))
        combined = frame.copy(); combined.iloc[:, :49] = missing.to_numpy()
        with self.assertRaisesRegex(ValueError, 'Missing or invalid'):
            validate_monthly(combined)


class SeasonalitySignalTests(unittest.TestCase):
    def test_complete_family_matches_independent_direct_lags_with_ties_and_layouts(self):
        r = np.round(np.random.default_rng(1239).normal(.006, .05, (312, 12)), 4)
        r[:, 3] = r[:, 2]  # Genuine source-precision ties remain tied.
        for data in (r, np.asfortranarray(r), r[:, ::-1]):
            positions, fast = seasonal_targets(data)
            expected_positions, direct = direct_targets(data)
            np.testing.assert_array_equal(positions, expected_positions)
            self.assertEqual(tuple(fast), NAMES)
            for name in NAMES:
                with self.subTest(name=name):
                    np.testing.assert_allclose(fast[name], direct[name], rtol=1e-9, atol=1e-11)
        _, tied = seasonal_targets(np.full((264, 8), .01))
        for value in tied.values():
            np.testing.assert_array_equal(value, 0)

    def test_known_annual_lag_and_average_rank_ties(self):
        r = np.zeros((264, 6))
        r[228] = np.array([3, 1, 1, -2, 0, -1])*.01  # Lag 12 at month 240.
        _, targets = seasonal_targets(r)
        expected = np.array([2.5, 1, 1, -2.5, -.5, -1.5])/9
        np.testing.assert_allclose(targets['seasonal5'][0], expected, atol=1e-15)
        np.testing.assert_allclose(targets['seasonal20'][0], expected, atol=1e-15)
        # An otherwise separate lag-240 signal enters only the twenty-year rule.
        r[0] = [0, 0, 0, .5, 0, 0]
        _, changed = seasonal_targets(r)
        np.testing.assert_array_equal(changed['seasonal5'][0], targets['seasonal5'][0])
        self.assertGreater(changed['seasonal20'][0, 3], changed['seasonal20'][0, 0])

    def test_future_and_last_month_do_not_change_available_targets(self):
        r = np.random.default_rng(901).normal(.005, .04, (360, 16))
        positions, baseline = seasonal_targets(r)
        _, prefix = seasonal_targets(r[:300])
        changed = r.copy(); changed[299:] += np.linspace(-.3, .3, 16)
        _, future = seasonal_targets(changed)
        matured = r.copy(); matured[298] = np.linspace(-.7, .7, 16)
        _, lag2 = seasonal_targets(matured)
        for name in NAMES:
            np.testing.assert_allclose(prefix[name], baseline[name][:60], atol=1e-13)
            np.testing.assert_allclose(future[name][positions <= 300], baseline[name][positions <= 300], atol=1e-13)
        self.assertFalse(np.allclose(lag2['momentum_12_2'][60], baseline['momentum_12_2'][60]))
        np.testing.assert_array_equal(lag2['seasonal20'][60], baseline['seasonal20'][60])

    def test_residual_controls_neutrality_and_blend_gross(self):
        r = np.random.default_rng(555).normal(.005, .04, (330, 24))
        pos, targets = seasonal_targets(r)
        residual = targets['seasonal_residual20']
        vol = np.array([r[t-13:t-1].std(axis=0, ddof=1) for t in pos])
        vol_ranks = pd.DataFrame(np.round(vol, 12)).rank(axis=1, method='average').to_numpy(copy=True)
        vol_ranks -= vol_ranks.mean(axis=1, keepdims=True)
        np.testing.assert_allclose(np.sum(residual*vol_ranks, axis=1), 0, atol=1e-10)
        np.testing.assert_allclose(np.sum(residual*targets['momentum_12_2'], axis=1), 0, atol=1e-12)
        for weights in targets.values():
            np.testing.assert_allclose(weights.sum(axis=1), 0, atol=1e-12)
            np.testing.assert_allclose(np.abs(weights).sum(axis=1), 1, atol=1e-12)

    def test_invalid_signal_inputs_are_rejected(self):
        valid = np.zeros((264, 4))
        nan = valid.copy(); nan[2, 0] = np.nan
        loss = valid.copy(); loss[2, 0] = -1
        for bad in (valid[:263], np.zeros((1201, 4)), np.zeros((264, 3)),
                    np.zeros((264, 65)), np.zeros(264), nan, loss):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                seasonal_targets(bad)


class MonthlyLedgerTests(unittest.TestCase):
    def test_hand_cash_interest_borrow_drift_trades_and_final_liquidation(self):
        result = monthly_book([[.1, -.1], [.2, .1]], [.01, .02], [[.5, -.5], [.5, -.5]],
                              trade_bps=10, borrow_bps=120)
        first, second = result['periods']
        # Start 1; initial fee .001, interest .00999, borrow .0005, asset P&L .1.
        self.assertAlmostEqual(first['nav'], 1.10849, places=13)
        self.assertAlmostEqual(first['trade_cost_over_start_nav'], .001, places=14)
        self.assertAlmostEqual(first['borrow_cost_over_start_nav'], .0005, places=14)
        self.assertAlmostEqual(first['excess_return'], .09849, places=13)
        # Second targets .554245/- .554245 versus drifted .55/- .45; trades .10849.
        # Before final liquidation the two positions are .665094/- .6096695.
        self.assertAlmostEqual(second['traded_notional_over_start_nav'], (.10849+1.2747635)/1.10849, places=13)
        self.assertAlmostEqual(second['trade_cost_over_start_nav'], (.00010849+.0012747635)/1.10849, places=13)
        self.assertAlmostEqual(second['borrow_cost_over_start_nav'], .0005, places=14)
        self.assertAlmostEqual(second['nav'], 1.1841446317, places=12)
        self.assertAlmostEqual(second['excess_return'], 1.1841446317/1.10849-1-.02, places=13)
        self.assertAlmostEqual(result['metrics']['final_nav'], second['nav'], places=14)

    def test_frictionless_self_financing_identity_and_cash_only(self):
        rng = np.random.default_rng(432)
        r = rng.normal(.005, .07, (24, 8)); rf = np.linspace(.001, .003, 24)
        w = rng.normal(size=r.shape); w -= w.mean(axis=1, keepdims=True)
        w /= np.abs(w).sum(axis=1, keepdims=True)
        result = monthly_book(r, rf, w, trade_bps=0, borrow_bps=0)
        contribution = np.sum(r*w, axis=1)
        np.testing.assert_allclose([p['excess_return'] for p in result['periods']], contribution, atol=1e-14)
        np.testing.assert_allclose([p['nav'] for p in result['periods']], np.cumprod(1+rf+contribution), atol=1e-13)
        cash = monthly_book(r, rf, np.zeros_like(w), trade_bps=25, borrow_bps=300)
        np.testing.assert_allclose([p['nav'] for p in cash['periods']], np.cumprod(1+rf), atol=1e-14)
        np.testing.assert_allclose([p['excess_return'] for p in cash['periods']], 0, atol=1e-14)
        self.assertIsNone(cash['metrics']['excess_sharpe'])
        self.assertTrue(all(p['traded_notional_over_start_nav'] == 0 for p in cash['periods']))

    def test_bankruptcy_stops_without_later_recovery(self):
        result = monthly_book([[0, 5], [0, -0.9], [0, -0.9]], [0, 0, 0],
                              [[.5, -.5]]*3, trade_bps=0, borrow_bps=0)
        self.assertEqual(result['status'], 'bankrupt')
        self.assertIsNone(result['metrics'])
        self.assertEqual(len(result['periods']), 1)
        self.assertAlmostEqual(result['periods'][0]['nav'], -1.5)

    def test_bad_inputs_and_unfunded_exposure_are_rejected(self):
        r = np.zeros((2, 2)); rf = np.zeros(2); w = np.array([[.5, -.5]]*2)
        cases = [(r, rf, w*2, 0, 0), (r, rf, np.ones_like(w)*.5, 0, 0),
                 (r, rf[:1], w, 0, 0), (r, rf, w, -1, 0), (r, rf, w, 0, np.inf),
                 (r-1, rf, w, 0, 0), (r, rf-1, w, 0, 0),
                 (r+np.nan, rf, w, 0, 0)]
        for number, (a, b, c, trade, borrow) in enumerate(cases):
            with self.subTest(number=number), self.assertRaises(ValueError):
                monthly_book(a, b, c, trade_bps=trade, borrow_bps=borrow)


if __name__ == '__main__':
    unittest.main()
