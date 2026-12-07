"""Fixed FIP-inspired industry experiments, with exact daily cost scenarios."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .beta_study import BetaStudyConfig, monthly_schedule
from .ledger import simulate_book_family
from .metrics import rank_ic_array
from .path_signals import PATH_RULES, conditional_weights, path_measures, path_specs
from .statistics import paired_sharpe_intervals, simultaneous_mean_bands


@dataclass(frozen=True)
class PathStudyConfig(BetaStudyConfig):
    """Base funding/trading convention; alternative costs are predeclared below."""


def path_protocol(portfolio_count, config):
    return {'portfolio_count': portfolio_count, 'candidate_count': len(PATH_RULES),
            'reference': 'momentum_12m_tercile', 'primary_comparison': 'fip_id_tilt',
            'additional_predeclared_contrast': ['fip_continuous_half', 'fip_discrete_half'],
            'formation': 'Twelve complete calendar months before the skipped most-recent month; literal PRET in the FIP paper. Separate eleven-month momentum control.',
            'holding': 'One month between successive first-session closes; an industry adaptation, not six-month overlapping stock cohorts.',
            'warmup_calendar_months': 24, 'development_selection': 'none', 'minimum_common_assets': 10,
            'idmag_arithmetic': 'Signed integer coefficient sum, followed by one division by 15*N; no floating per-observation coefficient summation.',
            'base_costs': {k: v for k, v in asdict(config).items() if k in {'cost_bps', 'borrow_bps_annual', 'financing_spread_bps_annual'}},
            'cost_scenarios': {
                'frictionless': {'cost_bps': 0., 'borrow_bps_annual': 0., 'financing_spread_bps_annual': 0.},
                'base': {k: v for k, v in asdict(config).items() if k in {'cost_bps', 'borrow_bps_annual', 'financing_spread_bps_annual'}},
                'stress': {'cost_bps': 25., 'borrow_bps_annual': 300., 'financing_spread_bps_annual': 100.}},
            'inference': 'Joint paired 3-month-block Sharpe differences for all seven nonreference books plus continuous-minus-discrete; base cost only. Separate target-weight rank-IC family.',
            'tie_policy': 'Average ranks; midpoint terciles; median quality ties enter both half controls; fewer than two members in either leg produces cash.'}


def prepare_path_targets(panel, config):
    config.validate()
    measures, audit = path_measures(panel)
    first = (panel.close.index[0].to_period('M') + 24).start_time
    entries, positions = monthly_schedule(panel.close.index, first)
    boundary = pd.Timestamp(config.holdout_start)
    development = np.flatnonzero(panel.close.index[entries[1:]] < boundary)
    holdout = np.flatnonzero(panel.close.index[entries[:-1]] >= boundary)
    if len(development) < 24 or len(holdout) < 24:
        raise ValueError('Need 24 complete development and 24 complete holdout intervals after warmup.')
    targets = {name: [] for name in PATH_RULES}
    traces = {name: [] for name in PATH_RULES}
    eligibility = []
    for t in positions:
        month = panel.close.index[t].to_period('M')
        row = {name: frame.loc[month].to_numpy() for name, frame in measures.items()}
        common = np.isfinite(np.stack(list(row.values()))).all(axis=0) & panel.eligible.iloc[t].to_numpy()
        eligibility.append(common)
        for name, (measure, construction) in PATH_RULES.items():
            pret = row[measure] if construction == 'rank' else row['pret12']
            w = conditional_weights(pret, row[measure], construction, common)
            targets[name].append(w)
            positive, negative = np.maximum(w, 0), np.maximum(-w, 0)

            def weighted_mean(values, weight):
                held = weight > 0
                return float(values[held] @ weight[held] / weight.sum()) if held.any() else None

            traces[name].append({'signal_date': str(panel.close.index[t].date()),
                                 'last_formation_month': str(month - 1), 'common_available_assets': int(common.sum()),
                                 'long_count': int((w > 0).sum()), 'short_count': int((w < 0).sum()),
                                 'maximum_absolute_weight': float(np.max(np.abs(w))),
                                 'weighted_momentum_long': weighted_mean(pret, positive),
                                 'weighted_momentum_short': weighted_mean(pret, negative),
                                 'weighted_id_long': weighted_mean(row['id'], positive),
                                 'weighted_id_short': weighted_mean(row['id'], negative)})
    return entries, development, holdout, {name: np.asarray(w) for name, w in targets.items()}, traces, audit, np.asarray(eligibility)


def annual_mean_attribution(periods):
    """Additive arithmetic mean accounting, deliberately not a CAGR attribution."""
    keys = ('asset_pnl', 'cash_interest', 'risk_free_return', 'transaction_cost', 'stock_borrow_cost', 'financing_spread_cost', 'excess_return')
    return {'observed_periods': len(periods), **{key: float(12 * np.mean([p[key] for p in periods])) for key in keys}} if periods else None


def run_path_study(panel, risk_free, config=PathStudyConfig()):
    entries, development, holdout, targets, traces, audit, eligibility = prepare_path_targets(panel, config)
    protocol = path_protocol(len(panel.close.columns), config)

    def evaluate(indices, costs):
        path = np.r_[entries[indices], entries[indices[-1] + 1]]
        return simulate_book_family(panel, risk_free, path, {name: w[indices] for name, w in targets.items()}, **costs)

    books = evaluate(holdout, protocol['base_costs'])
    dev_books = evaluate(development, protocol['base_costs'])
    reference = protocol['reference']
    pairs = [(name, reference) for name in books if name != reference]
    pairs += [tuple(protocol['additional_predeclared_contrast'])]
    valid_pairs, excluded = [], []
    for pair in pairs:
        if all(books[name]['metrics'] is not None and books[name]['metrics']['sharpe_excess'] is not None for name in pair):
            valid_pairs.append(pair)
        else:
            excluded.append(list(pair))
    comparisons, inference = [], {'status': 'no_complete_nondegenerate_pairs', 'excluded_pairs': excluded}
    if valid_pairs:
        managed = np.column_stack([[p['excess_return'] for p in books[left]['periods']] for left, _ in valid_pairs])
        baseline = np.column_stack([[p['excess_return'] for p in books[right]['periods']] for _, right in valid_pairs])
        bands = paired_sharpe_intervals(managed, baseline, repeats=config.bootstrap_repeats)
        inference = {k: v for k, v in bands.items() if k != 'bands'}
        inference['excluded_pairs'] = excluded
        for (left, right), band in zip(valid_pairs, bands['bands']):
            comparisons.append({'left': left, 'right': right, 'paired_sharpe_difference': band})
            if right == reference:
                books[left]['paired_sharpe_difference'] = band
    labels = panel.close.to_numpy()[entries[holdout + 1]] / panel.close.to_numpy()[entries[holdout]] - 1
    names = list(books)
    ic = np.asarray([[rank_ic_array(np.where(eligibility[i], targets[name][i], np.nan), label) for name in names]
                     for i, label in zip(holdout, labels)], dtype=float)
    ic_inference = simultaneous_mean_bands(ic, repeats=config.bootstrap_repeats)
    for j, name in enumerate(names):
        books[name]['target_diagnostics'] = [traces[name][i] for i in holdout]
        books[name]['annualized_mean_attribution'] = annual_mean_attribution(books[name]['periods'])
        books[name]['target_weight_rank_ic'] = {'meaning': 'Rank correlation of intended portfolio weights within the common signal-date eligible universe, including eligible zero-weight assets, with subsequent gross industry returns; not a standalone raw-characteristic IC.',
                                               'valid_periods': int(np.isfinite(ic[:, j]).sum()),
                                               'mean_over_valid_periods': float(np.nanmean(ic[:, j])) if np.isfinite(ic[:, j]).any() else None,
                                               'period_values': [float(x) if np.isfinite(x) else None for x in ic[:, j]],
                                               'joint_band': ic_inference['bands'][j]}
        if books[name]['metrics'] is not None:
            books[name]['status'] = 'retained_exploratory_not_validated'
    scenarios = {}
    for scenario, costs in protocol['cost_scenarios'].items():
        values = books if scenario == 'base' else evaluate(holdout, costs)
        scenarios[scenario] = {name: {'metrics': b['metrics'], 'failure': b.get('failure'),
                                     'annualized_mean_attribution': annual_mean_attribution(b['periods'])}
                               for name, b in values.items()}
    return {'kind': 'momentum_path_study', 'data_kind': 'research_portfolio', 'provenance': panel.provenance,
            'universe': {'kind': 'industry_research_portfolios', 'portfolio_count': len(panel.close.columns), 'members': list(panel.close.columns)},
            'config': asdict(config), 'study_protocol': protocol, 'candidate_definitions': path_specs(), 'candidate_count': len(names),
            'reference': reference, 'primary_comparison': protocol['primary_comparison'],
            'selection_rule': 'All eight books and cost scenarios fixed before evaluation; no return-label fitting or winner selection.',
            'holdout_entry': str(panel.close.index[entries[holdout[0]]].date()), 'last_exit': str(panel.close.index[entries[holdout[-1] + 1]].date()),
            'development': {'entry': str(panel.close.index[entries[development[0]]].date()),
                            'last_exit': str(panel.close.index[entries[development[-1] + 1]].date()),
                            'books': {name: {k: v for k, v in b.items() if k != 'periods'} for name, b in dev_books.items()}},
            'books': books, 'comparisons': comparisons, 'inference': inference, 'cost_scenarios': scenarios,
            'input_audit': audit, 'ic_inference': {k: v for k, v in ic_inference.items() if k != 'bands'},
            'positive_joint_sharpe_comparisons': [p['left'] + ' minus ' + p['right'] for p in comparisons if p['paired_sharpe_difference']['simultaneous_low_95'] > 0],
            'failed_books': [name for name, book in books.items() if book['metrics'] is None],
            'flags': ['EXPLORATORY_FIP_INDUSTRY_ADAPTATION_NOT_STOCK_REPLICATION', 'ALL_FIXED_CONTROLS_AND_COST_SCENARIOS_RETAINED']
                     + (['INCOMPLETE_TARGET_WEIGHT_IC_EXCLUDED_FROM_JOINT_BANDS'] if ic_inference['excluded_columns'] else []),
            'limitations': [
                'The U.S. paper conditions stock momentum on information discreteness. Aggregated industries, terciles, half-samples/rank tilts and one-month holding differ from its stock quintiles and six-month portfolios.',
                'Twelve-month PRET skips the most recent month. The separate eleven-month control preserves the prior project convention; their difference is not attributed to path information.',
                'ID is undirected quality conditional on winners/losers, not an unconditional standalone alpha. Tilt weights prefer low ID in both legs; the high-ID half is retained as a fixed opposite-quality control.',
                'ID includes zero days in the denominator; IDZ excludes them and is missing for an all-zero path. IDMAG uses the literal printed equation (2) weights and average-rank quintile ties without extra normalization. Integer coefficients are summed before division to preserve theoretical score ties; source-return reconstruction precision is not repaired by this step.',
                'Coverage of at least 90% and 200 daily observations, plus a common finite-measure universe, are project conventions. Cumulative formation returns use endpoint prices; missing daily returns are not bridged.',
                'Sequential conditioning can change momentum strength and concentration. Saved weighted formation returns, ID, position counts and maximum weights expose this tradeoff; no size or beta neutrality is claimed.',
                'Costs are scenarios, not measured industry implementation costs. Cash earns daily RF; actual drifting positions determine trades, borrow fees and financing. Underlying constituent trading and capacity are not observed.',
                'Each cost scenario reruns the daily ledger with identical signals/targets. Annualized attribution sums arithmetic period means; it is not a CAGR decomposition or an approximate fee subtraction.',
                'Base-cost joint bands include seven comparisons against the fixed reference and continuous minus discrete. Incomplete/constant pairs are excluded explicitly. Cost-scenario outcomes and target-weight IC form descriptive or separate exploratory analyses.',
                'Historical tests reuse related U.S. market history and current source vintages. Neither stronger results nor narrower intervals would be untouched prospective evidence.',
                'No raw prices, daily returns or per-asset factor arrays are saved. Failed books and weak outcomes remain in the evidence store.']}
