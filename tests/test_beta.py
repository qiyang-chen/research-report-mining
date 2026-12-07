import dataclasses
import unittest

import numpy as np
import pandas as pd

from digalpha.beta import CalendarYears, beta_weights, estimate_betas
from digalpha.beta_study import BetaStudyConfig, monthly_schedule, prepare_beta_targets, run_beta_study
from digalpha.data import synthetic_panel
from digalpha.ledger import BookFailure, simulate_book_family, simulate_monthly_books


class BetaEstimatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = synthetic_panel(1600, 12, 201)
        cls.betas = estimate_betas(cls.panel)

    def test_calendar_year_window_respects_leap_day_and_excludes_left_boundary(self):
        dates = pd.date_range('2019-02-27', '2020-03-02')
        values = pd.Series(np.arange(len(dates)), index=dates)
        got = values.rolling(CalendarYears(dates, 1), min_periods=1).sum()
        for date in ('2020-02-28', '2020-02-29', '2020-03-01'):
            end = pd.Timestamp(date)
            self.assertEqual(got.loc[end], values.loc[(values.index > end - pd.DateOffset(years=1)) & (values.index <= end)].sum())

    def test_beta_matches_direct_window_oracle(self):
        panel = self.panel
        t = 1400
        date = panel.close.index[t]
        stock = np.log1p(panel.returns.iloc[:, 0])
        market = np.log1p(panel.market_close.pct_change(fill_method=None))
        one = (stock.index > date - pd.DateOffset(years=1)) & (stock.index <= date)
        five = (stock.index > date - pd.DateOffset(years=5)) & (stock.index <= date)
        x, y = stock.rolling(3).sum()[five], market.rolling(3).sum()[five]
        paired = pd.concat([x, y], axis=1).dropna()
        expected = np.corrcoef(paired.to_numpy().T)[0, 1] * stock[one].std() / market[one].std()
        self.assertAlmostEqual(self.betas['separated_calendar'].iloc[t, 0], expected, places=11)
        self.assertAlmostEqual(self.betas['separated_calendar_shrunk'].iloc[t, 0], 0.6 * expected + 0.4, places=11)

    def test_minimum_observations_and_missing_data_not_filled(self):
        self.assertTrue(self.betas['separated_calendar'].iloc[:752].isna().all().all())
        self.assertTrue(self.betas['separated_calendar'].iloc[752].notna().all())
        changed = dataclasses.replace(self.panel, close=self.panel.close.copy())
        changed.close.iloc[500:510, 0] = np.nan
        betas = estimate_betas(changed)['separated_calendar']
        self.assertTrue(betas.iloc[752:765, 0].isna().all())
        self.assertTrue(betas.iloc[765, 0] == betas.iloc[765, 0])

    def test_future_prices_and_truncation_cannot_change_earlier_estimates(self):
        changed = dataclasses.replace(self.panel, close=self.panel.close.copy())
        changed.close.iloc[1300:] *= np.linspace(1, 4, 300)[:, None]
        actual = estimate_betas(changed)
        prefix = dataclasses.replace(self.panel, **{name: getattr(self.panel, name).iloc[:1300]
                                                  for name in ('close','market_close','eligible','dollar_volume','market_cap','sector')})
        short = estimate_betas(prefix)
        for name in actual:
            np.testing.assert_allclose(actual[name].iloc[:1300], self.betas[name].iloc[:1300], equal_nan=True, atol=1e-11)
            np.testing.assert_allclose(short[name], self.betas[name].iloc[:1300], equal_nan=True, atol=1e-11)

    def test_shrinkage_preserves_rank_weights_but_changes_bab_scaling(self):
        beta = np.linspace(0.3, 1.9, 12)
        np.testing.assert_array_equal(beta_weights(beta)[0], beta_weights(0.6 * beta + 0.4)[0])
        raw, detail = beta_weights(beta, 'bab')
        shrunk = beta_weights(0.6 * beta + 0.4, 'bab')[0]
        self.assertFalse(np.allclose(raw, shrunk))
        self.assertLess(abs(raw @ beta), 1e-12)
        limited, cap = beta_weights(beta, 'bab', gross_cap=1)
        self.assertAlmostEqual(abs(limited).sum(), 1)
        self.assertLess(abs(limited @ beta), 1e-12)
        self.assertLess(cap['cap_multiplier'], 1)
        self.assertAlmostEqual(beta_weights(beta)[0].sum(), 0)

    def test_invalid_leg_betas_and_constant_or_short_cross_sections_rejected(self):
        for betas in (np.ones(12), np.linspace(-2, -1, 12), np.arange(9)):
            with self.assertRaises(ValueError):
                beta_weights(betas, 'bab')


class DailyLedgerTests(unittest.TestCase):
    def setUp(self):
        self.panel = synthetic_panel(320, 10, 19)
        dates = pd.date_range('2020-01-01', periods=320, freq='D')
        for name in ('close','market_close','eligible','dollar_volume','market_cap','sector'):
            getattr(self.panel, name).index = dates
        self.panel.close.loc[:, :] = 100.0
        self.rf = pd.Series(0.0, index=dates)

    def run_book(self, entries, weights, **kwargs):
        return simulate_monthly_books(self.panel, self.rf, entries, {'test': weights}, **kwargs)['test']

    def test_cash_only_matches_compounded_risk_free(self):
        self.rf.iloc[:] = 0.001
        result = self.run_book([1, 4], np.zeros((1, 10)), cost_bps=10)
        self.assertAlmostEqual(result['periods'][0]['net_return'], 1.001**3 - 1)
        self.assertAlmostEqual(result['periods'][0]['excess_return'], 0)

    def test_hand_computed_financed_long_short_day(self):
        self.rf.iloc[:] = 0.001
        self.panel.close.iloc[2, 0] = 110
        self.panel.close.iloc[2, 1] = 90
        w = np.zeros((1, 10)); w[0, :2] = [2.0, -0.3]
        result = self.run_book([1, 2], w, cost_bps=10, borrow_bps_annual=100, financing_spread_bps_annual=50)
        p = result['periods'][0]
        start_fee = 2.3 * 0.001
        cash = 1 - 1.7 - start_fee
        interest = cash * 0.001
        financing = -cash * 0.005 / 365
        borrow = 0.3 * 0.01 / 365
        liquidation_fee = (2.2 + 0.27) * 0.001
        expected = 0.23 + interest - financing - borrow - start_fee - liquidation_fee
        self.assertAlmostEqual(p['net_return'], expected, places=12)
        self.assertAlmostEqual(p['asset_pnl'], 0.23)
        self.assertAlmostEqual(p['financing_spread_cost'], financing)
        self.assertAlmostEqual(p['stock_borrow_cost'], borrow)

    def test_full_nav_matches_bab_excess_return_identity_without_fees(self):
        self.rf.iloc[:] = 0.001
        self.panel.close.iloc[2, :5] = 110
        self.panel.close.iloc[2, 5:] = 105
        beta = np.linspace(0.5, 1.5, 10)
        weights = beta_weights(beta, 'bab')[0]
        result = self.run_book([1, 2], [weights], cost_bps=0, borrow_bps_annual=0, financing_spread_bps_annual=0)
        returns = self.panel.close.iloc[2].to_numpy() / 100 - 1
        self.assertAlmostEqual(result['periods'][0]['excess_return'], weights @ (returns - 0.001), places=12)

    def test_rebalance_includes_nav_drift_and_final_liquidation(self):
        weights = np.zeros((2, 10)); weights[:, 0] = 1
        result = self.run_book([1, 2, 3], weights, cost_bps=10, borrow_bps_annual=0, financing_spread_bps_annual=0)
        self.assertAlmostEqual(result['periods'][-1]['ending_nav'], 0.998)
        self.assertAlmostEqual(result['periods'][1]['turnover'], 1 / 0.999)

    def test_daily_drawdown_catches_recovered_intramonth_loss(self):
        self.panel.close.iloc[2, 0] = 50
        w = np.zeros((1, 10)); w[0, 0] = 1
        result = self.run_book([1, 3], w, cost_bps=0, borrow_bps_annual=0, financing_spread_bps_annual=0)
        self.assertEqual(result['metrics']['max_drawdown'], 0)
        self.assertEqual(result['metrics']['daily_close_max_drawdown'], -0.5)

    def test_missing_held_intermediate_price_is_rejected(self):
        self.panel.close.iloc[2, 0] = np.nan
        w = np.zeros((1, 10)); w[0, 0] = 1
        with self.assertRaisesRegex(ValueError, 'daily total return'):
            self.run_book([1, 3], w)

    def test_pre_execution_move_is_not_earned(self):
        self.panel.close.iloc[1:, 0] = 200
        w = np.zeros((1, 10)); w[0, 0] = 1
        result = self.run_book([1, 3], w, cost_bps=0, borrow_bps_annual=0, financing_spread_bps_annual=0)
        self.assertEqual(result['periods'][0]['net_return'], 0)

    def test_failed_book_is_retained_without_stopping_or_changing_other_books(self):
        self.panel.close.iloc[2, 0] = 40
        failed = np.zeros((1, 10)); failed[0, 0] = 2
        good = np.zeros((1, 10)); good[0, 1] = 0.5
        options = dict(cost_bps=0, borrow_bps_annual=0, financing_spread_bps_annual=0)
        with self.assertRaises(BookFailure):
            simulate_monthly_books(self.panel, self.rf, [1, 2], {'bad': failed, 'good': good}, **options)
        family = simulate_book_family(self.panel, self.rf, [1, 2], {'bad': failed, 'good': good}, **options)
        self.assertIsNone(family['bad']['metrics'])
        self.assertEqual(family['bad']['status'], 'failed_bankruptcy')
        self.assertAlmostEqual(family['bad']['failure']['terminal_nav'], -0.2)
        self.assertEqual(family['good'], simulate_monthly_books(self.panel, self.rf, [1, 2], {'good':good}, **options)['good'])


class BetaStudyTests(unittest.TestCase):
    def test_calendar_signals_are_previous_close_and_no_partial_final_interval(self):
        dates = pd.bdate_range('2000-01-01', periods=1800)
        entries, signals = monthly_schedule(dates, '2003-01-01')
        np.testing.assert_array_equal(signals, entries[:-1] - 1)
        self.assertTrue(all(dates[e].month != dates[s].month for e, s in zip(entries, signals)))
        self.assertLess(entries[-1], len(dates) - 1)

    def test_fixed_study_and_causal_targets(self):
        panel = synthetic_panel(2100, 12, 221)
        config = BetaStudyConfig(holdout_start='2024-01-01', bootstrap_repeats=99)
        entries, weights, _ = prepare_beta_targets(panel, config)
        changed = dataclasses.replace(panel, close=panel.close.copy())
        cutoff = int(entries[15])
        changed.close.iloc[cutoff:] *= np.linspace(1, 2, len(panel.close)-cutoff)[:, None]
        altered = prepare_beta_targets(changed, config)[1]
        for name in weights:
            np.testing.assert_allclose(weights[name][:16], altered[name][:16], atol=1e-11)
        rf = pd.Series(0.0001, index=panel.close.index)
        result = run_beta_study(panel, rf, config)
        self.assertEqual(len(result['books']), 12)
        self.assertEqual(result['inference']['family_size'], 11)
        for item in result['shrinkage_rank_identity'].values():
            self.assertEqual(item['maximum_target_weight_difference'], 0)
            self.assertEqual(item['maximum_net_return_difference'], 0)
        from digalpha.book_replay import verify_book_record
        replay = verify_book_record(result, repeats=99)
        self.assertEqual(replay['metric_groups_verified'], 12)
        self.assertEqual(replay['paired_comparisons_verified'], 11)
        result['books'][result['primary_comparison']]['mean_improvement_familywise_p'] += .1
        with self.assertRaisesRegex(ValueError, 'familywise_p'):
            verify_book_record(result, repeats=99)


if __name__ == '__main__':
    unittest.main()
