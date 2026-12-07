"""Fixed beta-estimator/portfolio ablations on U.S. industry research portfolios."""

import hashlib
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .beta import beta_study_specs, beta_weights, estimate_betas
from .factor_data import FILES, ROOT, parse_factor_archive
from .industry import fetch_industry_panel
from .ledger import simulate_book_family
from .network import request_bytes
from .statistics import max_stat_bootstrap, paired_sharpe_intervals, simultaneous_mean_bands


@dataclass(frozen=True)
class BetaStudyConfig:
    holdout_start: str = "2018-01-01"
    cost_bps: float = 10.0
    borrow_bps_annual: float = 100.0
    financing_spread_bps_annual: float = 50.0
    bootstrap_repeats: int = 999

    def validate(self):
        date = pd.Timestamp(self.holdout_start)
        if date.tz is not None or date.day != 1 or date != date.normalize():
            raise ValueError("Holdout starts at a timezone-naive first day of a calendar month.")
        for value in (self.cost_bps, self.borrow_bps_annual, self.financing_spread_bps_annual):
            if not np.isfinite(value) or not 0 <= value <= 1000:
                raise ValueError("Study cost scenarios must lie in 0..1000 bps.")
        if not isinstance(self.bootstrap_repeats, int) or not 99 <= self.bootstrap_repeats <= 4999:
            raise ValueError("Use 99..4999 bootstrap repetitions.")


def fetch_industry_research_inputs(start="1990-01-01", end=None, *, factor_model='ff5', portfolio_count=12, return_basis='source'):
    if factor_model not in {'ff3', 'ff5'}:
        raise ValueError('Use the official FF3 or FF5 daily model.')
    panel, industry_metadata = fetch_industry_panel(start, end, portfolio_count=portfolio_count, return_basis=return_basis)
    url = ROOT + (FILES['ff5_daily'] if factor_model == 'ff5' else 'F-F_Research_Data_Factors_daily_CSV.zip')
    payload = request_bytes(url)
    columns = ('Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'RF') if factor_model == 'ff5' else ('Mkt-RF', 'SMB', 'HML', 'RF')
    factors = parse_factor_archive(payload, columns, 'daily',
                                   start=str(panel.close.index[0].to_period('M')), end=str(panel.close.index[-1].to_period('M')))
    factors = factors.loc[panel.close.index[0]:panel.close.index[-1]]
    if not factors.index.equals(panel.close.index):
        raise ValueError("Industry and market calendars disagree; no inner join or forward fill.")
    market_return = factors['Mkt-RF'] + factors['RF']
    if (market_return <= -1).any():
        raise ValueError("Invalid published market return.")
    panel = replace(panel, market_close=100 * (1 + market_return).cumprod(),
                    provenance=f"PUBLIC_US_INDUSTRY_WITH_MARKET: Dartmouth {portfolio_count} industries and official U.S. Mkt-RF + RF").validate()
    metadata = {'provider': 'dartmouth_us_industries_with_market', 'source_scope': f'dartmouth_us_industry{portfolio_count}_ff_market',
                'industry_portfolios': portfolio_count, 'industry_method_url': industry_metadata.get('method_url'),
                'industry_reader': industry_metadata.get('reader'),
                'return_representation': industry_metadata.get('return_representation'),
                'research_domain': 'us_equity', 'retrieved_utc': datetime.now(timezone.utc).isoformat(),
                'download_bytes': len(payload) + industry_metadata['download_bytes'], 'raw_data_retained': False,
                'start': str(panel.close.index[0].date()), 'end': str(panel.close.index[-1].date()),
                'files': {'industries': {key: industry_metadata[key] for key in ('url', 'sha256', 'download_bytes')},
                          'market_daily': {'url': url, 'sha256': hashlib.sha256(payload).hexdigest(), 'download_bytes': len(payload)}},
                'market_definition': 'Official daily Mkt-RF + RF, compounded to total-return index; first return is rebased away.',
                'risk_free_definition': 'Official daily RF, used for each subsequent close-to-close cash accrual.'}
    metadata['daily_factor_model'] = factor_model
    return panel, factors, metadata


def fetch_beta_inputs(start="1990-01-01", end=None, *, return_basis='source'):
    panel, factors, metadata = fetch_industry_research_inputs(start, end, return_basis=return_basis)
    return panel, factors['RF'], metadata


def monthly_schedule(dates, holdout_start):
    """Previous month end signal; first session close execution; next first-session exit."""
    months = dates.to_period('M')
    starts = np.flatnonzero(np.r_[True, months[1:] != months[:-1]])
    starts = starts[starts > 0]  # Need a known prior close signal.
    starts = starts[dates[starts] >= pd.Timestamp(holdout_start)]
    if len(starts) < 25:
        raise ValueError("Need at least 24 complete monthly intervals after the holdout boundary.")
    if not months[starts].equals(pd.period_range(months[starts[0]], months[starts[-1]], freq='M')):
        raise ValueError("Monthly execution schedule contains a missing calendar month.")
    return starts, starts[:-1] - 1


def prepare_beta_targets(panel, config):
    config.validate()
    entries, signals = monthly_schedule(panel.close.index, config.holdout_start)
    estimates = estimate_betas(panel)
    definitions = beta_study_specs()
    targets, details = {}, {}
    for name, spec in definitions.items():
        weights, trace = [], []
        betas = estimates[spec['estimator']].to_numpy()
        for t in signals:
            values = np.where(panel.eligible.iloc[t].to_numpy(), betas[t], np.nan)
            w, diagnostic = beta_weights(values, spec['construction'], spec['gross_cap'])
            weights.append(w)
            trace.append({'signal_date': str(panel.close.index[t].date()), **diagnostic})
        targets[name], details[name] = np.asarray(weights), trace
    return entries, targets, details


def run_beta_study(panel, risk_free, config=BetaStudyConfig()):
    entries, targets, details = prepare_beta_targets(panel, config)
    books = simulate_book_family(panel, risk_free, entries, targets, cost_bps=config.cost_bps,
                                   borrow_bps_annual=config.borrow_bps_annual,
                                   financing_spread_bps_annual=config.financing_spread_bps_annual)
    names = list(books)
    reference_name = 'ols_252_rank'
    if books[reference_name]['metrics'] is None:
        return {'kind': 'failed_beta_study', 'provenance': panel.provenance, 'config': asdict(config),
                'books': books, 'candidate_definitions': beta_study_specs(), 'candidate_count': len(names),
                'positive_joint_sharpe_comparisons': [],
                'flags': ['REFERENCE_FAILED: no baseline comparison can be computed; every failed result is retained']}
    base = np.asarray([p['excess_return'] for p in books[reference_name]['periods']])
    failed_names = [name for name in names if books[name]['metrics'] is None]
    other_names = [name for name in names if name != reference_name and name not in failed_names]
    if not other_names:
        return {'kind': 'failed_beta_study', 'provenance': panel.provenance, 'config': asdict(config),
                'books': books, 'candidate_definitions': beta_study_specs(), 'candidate_count': len(names),
                'positive_joint_sharpe_comparisons': [], 'flags': ['ALL_COMPARISONS_FAILED: no finite inference is possible']}
    managed = np.column_stack([[p['excess_return'] for p in books[name]['periods']] for name in other_names])
    benchmark = np.tile(base[:, None], (1, len(other_names)))
    inference = paired_sharpe_intervals(managed, benchmark, repeats=config.bootstrap_repeats)
    mean_bands = simultaneous_mean_bands(managed - benchmark, repeats=config.bootstrap_repeats)
    pvalues = max_stat_bootstrap(managed - benchmark, repeats=config.bootstrap_repeats)
    for j, name in enumerate(other_names):
        books[name]['paired_sharpe_difference'] = inference['bands'][j]
        books[name]['mean_improvement_joint_band'] = mean_bands['bands'][j]
        books[name]['mean_improvement_familywise_p'] = pvalues['familywise_p'][j]
    for name in names:
        books[name]['target_diagnostics'] = details[name]
        if books[name]['metrics'] is not None:
            books[name]['status'] = 'retained_exploratory_not_validated'
    rank_identities = {}
    for estimator in ('ols_252', 'separated_calendar'):
        raw, shrunk = estimator + '_rank', estimator + '_shrunk_rank'
        complete = books[raw]['metrics'] is not None and books[shrunk]['metrics'] is not None
        rank_identities[estimator] = {'maximum_target_weight_difference': float(np.max(np.abs(targets[raw] - targets[shrunk]))),
                                     'maximum_net_return_difference': float(np.max(np.abs(np.array([p['net_return'] for p in books[raw]['periods']]) - np.array([p['net_return'] for p in books[shrunk]['periods']])))) if complete else None}
    return {'kind': 'beta_construction_study', 'data_kind': 'research_portfolio', 'provenance': panel.provenance,
            'config': asdict(config), 'candidate_definitions': beta_study_specs(), 'candidate_count': len(names),
            'primary_comparison': 'separated_calendar_shrunk_bab_cap2', 'reference': reference_name,
            'selection_rule': 'No selection; estimator and portfolio ablations fixed before evaluation',
            'holdout_entry': str(panel.close.index[entries[0]].date()), 'last_exit': str(panel.close.index[entries[-1]].date()),
            'books': books, 'shrinkage_rank_identity': rank_identities,
            'failed_books': failed_names,
            'inference': {key: value for key, value in inference.items() if key != 'bands'},
            'positive_joint_sharpe_comparisons': [name for name in other_names if books[name]['paired_sharpe_difference']['simultaneous_low_95'] > 0],
            'flags': ['EXPLORATORY_INDUSTRY_STUDY_NOT_INDIVIDUAL_STOCK_BAB', 'ALL_PREDECLARED_RESULTS_RETAINED'],
            'limitations': [
                'This tests 12 industry research portfolios, not the original stock universe, and does not exactly replicate the published BAB factor.',
                'Failed books retain terminal evidence and no full-period Sharpe. Joint bands cover complete surviving comparisons only; failure-conditioned selection is not a fresh confirmatory test.',
                'Separate-volatility/correlation estimates use calendar-year windows and total-return logarithms; 750 valid overlapping three-day endpoints are required, a conservative explicit missing-data convention.',
                'Signals use the prior month-end close and execute at the next session close, one session later than an idealized month-end trade.',
                'Reported ex-ante beta neutrality is relative to that estimator; it need not imply realized market neutrality. Market regression alpha is descriptive, without a significance claim.',
                'Cash earns/pays published daily RF. Negative cash pays an additional spread; stock borrow fees use calendar days/365. Short proceeds are fully usable, with no margin calls or borrow failures.',
                'Costs apply to actual book trades including drift, first entry and last liquidation, but underlying industry constituent turnover, market impact and capacity are unavailable.',
                'Gross caps constrain pre-fee target exposures; fees and subsequent market moves can increase observed gross. No intramonth cap enforcement or stop loss is simulated.',
                'Daily-close drawdown includes fee events and differs from month-end drawdown; neither captures intraday extremes.',
                'Current-vintage official histories can be revised. Historical tests and related market history do not provide untouched prospective evidence.']}
