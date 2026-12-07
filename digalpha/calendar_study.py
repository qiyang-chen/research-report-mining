"""Fixed lottery/volatility experiments on small U.S. industry research panels."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .beta_study import BetaStudyConfig, monthly_schedule
from .calendar_signals import calendar_signals, calendar_specs, rank_weights
from .ledger import simulate_book_family
from .metrics import rank_ic_array
from .statistics import paired_sharpe_intervals, simultaneous_mean_bands


@dataclass(frozen=True)
class CalendarStudyConfig(BetaStudyConfig):
    """Identical financing conventions to the existing daily cash ledger."""


def calendar_protocol(portfolio_count):
    """Persist the comparison and universe before any candidate performance is computed."""
    return {'portfolio_count': portfolio_count, 'reference': 'momentum_12_2_lag0',
            'primary_comparison': 'mom_max5_blend_lag1', 'candidate_count': 13,
            'warmup_calendar_months': 24, 'development_selection': 'none',
            'execution': 'Next session close after prior month-end signal; next calendar-month first-session close exit.',
            'development_boundary': 'All development exits strictly before holdout; bridging interval excluded.',
            'inference': 'Paired 3-month circular-block Sharpe bands against fixed momentum; separate complete-column joint mean IC bands.',
            'publication_lag': '0/1 extra complete formation month; current-vintage sources, no historical availability certification.',
            'regression_conventions': {'minimum_daily_returns': 15, 'residual_ddof': 1, 'numerical_zero_volatility': 1e-12}}


def prepare_calendar_targets(panel, factors, config):
    config.validate()
    scores, audit = calendar_signals(panel, factors)
    # Two source years before evaluation; no fitted parameters or adaptive start.
    start = (panel.close.index[0].to_period('M') + 24).start_time
    entries, signal_positions = monthly_schedule(panel.close.index, start)
    boundary = pd.Timestamp(config.holdout_start)
    development = np.flatnonzero(panel.close.index[entries[1:]] < boundary)
    holdout = np.flatnonzero(panel.close.index[entries[:-1]] >= boundary)
    if len(development) < 24 or len(holdout) < 24:
        raise ValueError('Need 24 complete development and 24 complete holdout monthly intervals after warmup.')
    targets, raw_scores, traces = {}, {}, {}
    for name, spec in calendar_specs().items():
        vectors, values, trace = [], [], []
        for t in signal_positions:
            month = panel.close.index[t].to_period('M') - spec['formation_lag_months']
            score = scores[spec['signal']].loc[month].to_numpy().copy()
            score[~panel.eligible.iloc[t].to_numpy()] = np.nan
            values.append(score)
            vectors.append(rank_weights(score))
            trace.append({'signal_date': str(panel.close.index[t].date()), 'formation_month': str(month),
                          'available_assets': int(np.isfinite(score).sum())})
        targets[name], raw_scores[name], traces[name] = np.asarray(vectors), np.asarray(values), trace
    return entries, development, holdout, targets, raw_scores, traces, audit


def run_calendar_study(panel, factors, config=CalendarStudyConfig()):
    entries, development, holdout, targets, scores, traces, audit = prepare_calendar_targets(panel, factors, config)
    kwargs = dict(cost_bps=config.cost_bps, borrow_bps_annual=config.borrow_bps_annual,
                  financing_spread_bps_annual=config.financing_spread_bps_annual)

    def evaluate(indices):
        selected_entries = np.r_[entries[indices], entries[indices[-1] + 1]]
        return simulate_book_family(panel, factors['RF'], selected_entries,
                                    {name: w[indices] for name, w in targets.items()}, **kwargs)

    dev_books, books = evaluate(development), evaluate(holdout)
    names = list(books)
    reference = 'momentum_12_2_lag0'
    eligible = [name for name in names if books[name]['metrics'] is not None and
                books[name]['metrics']['sharpe_excess'] is not None]
    inference, positive = {'status': 'no_complete_reference_or_comparisons'}, []
    if reference in eligible and len(eligible) > 1:
        comparisons = [name for name in eligible if name != reference]
        managed = np.column_stack([[p['excess_return'] for p in books[name]['periods']] for name in comparisons])
        baseline = np.tile(np.asarray([p['excess_return'] for p in books[reference]['periods']])[:, None], (1, len(comparisons)))
        result = paired_sharpe_intervals(managed, baseline, repeats=config.bootstrap_repeats)
        inference = {key: value for key, value in result.items() if key != 'bands'}
        inference['excluded_books'] = [name for name in names if name not in eligible]
        for name, band in zip(comparisons, result['bands']):
            books[name]['paired_sharpe_difference'] = band
            if band['simultaneous_low_95'] > 0:
                positive.append(name)
    prices = panel.close.to_numpy()
    labels = prices[entries[holdout + 1]] / prices[entries[holdout]] - 1
    ics = np.asarray([[rank_ic_array(scores[name][i], label) for name in names] for i, label in zip(holdout, labels)], dtype=float)
    ic_bands = simultaneous_mean_bands(ics, repeats=config.bootstrap_repeats)
    for j, name in enumerate(names):
        books[name]['signal_trace'] = [traces[name][i] for i in holdout]
        books[name]['rank_ic'] = {'valid_periods': int(np.isfinite(ics[:, j]).sum()),
                                 'mean_over_valid_periods': float(np.nanmean(ics[:, j])) if np.isfinite(ics[:, j]).any() else None,
                                 'period_values': [float(v) if np.isfinite(v) else None for v in ics[:, j]],
                                 'joint_band': ic_bands['bands'][j]}
        if books[name]['metrics'] is not None:
            books[name]['status'] = 'retained_exploratory_not_validated'
    # Descriptive redundancy uses development dates only, including weak signals.
    redundancy = []
    for j, left in enumerate(names):
        for right in names[j + 1:]:
            correlations = [rank_ic_array(scores[left][i], scores[right][i]) for i in development]
            finite = [v for v in correlations if v is not None]
            redundancy.append({'left': left, 'right': right, 'valid_months': len(finite),
                               'mean_cross_sectional_rank_correlation': float(np.mean(finite)) if finite else None})
    return {'kind': 'calendar_characteristic_study', 'data_kind': 'research_portfolio', 'provenance': panel.provenance,
            'universe': {'kind': 'industry_research_portfolios', 'portfolio_count': len(panel.close.columns),
                         'members': list(panel.close.columns)},
            'study_protocol': calendar_protocol(len(panel.close.columns)),
            'config': asdict(config), 'candidate_definitions': calendar_specs(), 'candidate_count': len(names),
            'primary_comparison': 'mom_max5_blend_lag1', 'reference': reference,
            'selection_rule': 'All 13 definitions fixed before evaluation; no development/holdout winner selection or fitted return labels.',
            'holdout_entry': str(panel.close.index[entries[holdout[0]]].date()),
            'last_exit': str(panel.close.index[entries[holdout[-1] + 1]].date()),
            'development': {'entry': str(panel.close.index[entries[development[0]]].date()),
                            'last_exit': str(panel.close.index[entries[development[-1] + 1]].date()),
                            'books': {name: {k: v for k, v in book.items() if k != 'periods'} for name, book in dev_books.items()},
                            'rank_redundancy': redundancy},
            'books': books, 'input_audit': audit, 'inference': inference,
            'ic_inference': {key: value for key, value in ic_bands.items() if key != 'bands'},
            'positive_joint_sharpe_comparisons': positive,
            'failed_books': [name for name in names if books[name]['metrics'] is None],
            'flags': ['EXPLORATORY_INDUSTRY_PROXIES_NOT_STOCK_ANOMALY_REPLICATION', 'ALL_PREDECLARED_RESULTS_RETAINED'] +
                     (['INCOMPLETE_IC_COLUMNS_EXCLUDED_FROM_JOINT_BANDS: valid-month descriptive means are reported separately'] if ic_bands['excluded_columns'] else []),
            'limitations': [
                'Calendar MAX/MAX5 and FF3 residual-volatility ideas come from stock research. Aggregated industry returns cannot establish those stock-level effects, regardless of the number of industries.',
                'Monthly daily-return coverage minimum 15 and residual standard deviation ddof=1 are explicit project conventions, not claimed exact original replication.',
                'FF3 uses its own official daily file. Historical published factors and industry returns may be revised; contemporaneous availability is not certified. Extra one-month lag is a sensitivity test, not proof of availability.',
                'First source month and final unconfirmed month are discarded. Missing prices are not forward-filled. Monthly reversal controls require every daily return in the source month.',
                'Residualization controls ranks of total volatility and one-month reversal using the formation cross-section; portfolio re-ranking does not preserve zero control exposure. No size/industry-neutrality claim is made.',
                'The blend gives fixed equal weights to momentum and residual MAX5 ranks. In lag1 both components use the older formation month; it is not an optimized combination.',
                'Targets are dollar-neutral gross1 at rebalance, executed the next session close. Daily RF cash, calendar-day borrow fees, actual drift-aware trade costs and final liquidation are included; underlying industry constituent costs and capacity are unavailable.',
                'Development intervals exit strictly before holdout begins; the bridging interval is purged. Development statistics and dependence diagnostics do not select candidates.',
                'Joint Sharpe bands cover complete nonconstant surviving comparisons against momentum. Joint IC bands cover complete IC columns only. These are separate exploratory inference families and do not correct for earlier project experiments.',
                'No daily prices, official factor arrays, or per-security signal matrices are persisted. Saved monthly book returns are derived experiment evidence.']}
