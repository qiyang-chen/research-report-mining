"""Fixed U.S. value/momentum/profitability blends with constrained risk-only allocation."""

import hashlib
import json

import numpy as np
import pandas as pd

from .crash_study import COSTS
from .factor_data import FACTORS
from .mixture_weights import inverse_volatility_weights, rolling_covariance, shrink_diagonal, simplex_minimum_variance
from .statistics import paired_sharpe_intervals
from .volatility import excess_metrics

MIX_FACTORS = ('Mom', 'HML', 'RMW')
MIX_RULES = {'mom': ('single', [0]), 'value': ('single', [1]), 'profitability': ('single', [2]),
    'vm_equal': ('equal', [0, 1]), 'vm_invvol_frozen': ('invvol_frozen', [0, 1]),
    'vmr_equal': ('equal', [0, 1, 2]), 'vmr_invvol_frozen': ('invvol_frozen', [0, 1, 2]),
    'vmr_minvar_frozen': ('minvar_frozen', [0, 1, 2]),
    'vmr_invvol_rolling60': ('invvol_rolling', [0, 1, 2]),
    'vmr_minvar_rolling60': ('minvar_rolling', [0, 1, 2])}


def mixture_specs():
    return {name: {'method': method, 'input_factors': [MIX_FACTORS[j] for j in ids],
            'source_ids': ['us_value_momentum_everywhere', 'french_factor_data'], 'catalog_id': 'published_factor_mixture',
            'parent': None if method == 'single' else 'mom',
            'formula': 'Monthly portfolio spread = sum_j(w_j * factor_j). Nonnegative factor weights sum to one. Fixed calibration risk or trailing 60-month risk ending t-2. Minimum variance uses 50% diagonal covariance shrinkage and exact simplex-face enumeration.',
            'fidelity': 'U.S. published French HML/Mom plus profitability RMW; not original paper portfolios, global replication or stock-level signal integration. Inverse-volatility is diagonal risk weighting, not full covariance equal-risk contribution.',
            'role': 'component_control' if method == 'single' else 'fixed_blend'} for name, (method, ids) in MIX_RULES.items()}


def mixture_pairs():
    return [(name, 'mom') for name in MIX_RULES if name != 'mom'] + [
        ('vmr_equal', 'vm_equal'), ('vmr_minvar_frozen', 'vmr_equal'),
        ('vmr_minvar_rolling60', 'vmr_minvar_frozen'), ('vmr_invvol_rolling60', 'vmr_invvol_frozen')]


def mixture_protocol():
    return {'selection': 'None; all ten books, thirteen contrasts, three costs and three bootstrap blocks fixed.',
        'primary_comparison': ['vm_equal', 'mom'], 'paired_contrasts': [list(p) for p in mixture_pairs()],
        'calibration': '1964-01 through 1989-12; covariance and inverse-volatility weights are frozen after this interval.',
        'bridge': '1990-01 through 2016-12 descriptive only. Rolling methods use matured data from this history as specified, without selecting a model.',
        'evaluation': '2017-01 onward; revised, repeatedly observed U.S. market history, not an untouched holdout.',
        'risk_rules': 'Rolling 60-month covariance through t-2, ddof=1; shrinkage is exactly 0.5 toward its diagonal. No expected-return forecast, learned shrinkage intensity or risk floor.',
        'constraints': 'Nonnegative factor multipliers sum to 1. Each published zero-investment factor has conceptual +1/-1 legs. Sum of separate-leg gross exposures is 2 before unknown constituent netting.',
        'primary_inference': 'Joint paired Sharpe differences over thirteen contrasts with 3-month circular blocks; fixed 1/6-month sensitivity.',
        'cost_scenarios': {name: {'trade_bps_per_gross_target_change': c[0], 'annual_borrow_bps_per_short_exposure': c[1]} for name, c in COSTS.items()},
        'accounting': 'Monthly zero-investment spreads. Target changes charge two legs, including entry/final exit. Underlying constituent trades, netting, margin, drift and stock borrow are unavailable. No NAV/CAGR or further RF subtraction.',
        'diagnostics': 'Realized component arithmetic means and variance contributions, plus descriptive market/SMB and FF5+Mom regressions of gross spreads. Intercepts are descriptive; a constant mixture is algebraically spanned by its input factors and is not a new alpha.',
        'reproduction': 'Save a small monthly factor input trace; reproduce weights, costs and diagnostics offline. Raw response files and daily/individual-stock histories are not retained.'}


def mixture_input_trace(monthly):
    trace = {'months': [str(m) for m in monthly.index], 'columns': list(monthly.columns), 'values': monthly.to_numpy().tolist()}
    digest = hashlib.sha256(json.dumps(trace, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    return trace, digest


def prepare_mixture_weights(monthly):
    index = monthly.index
    if (not isinstance(index, pd.PeriodIndex) or index.freqstr != 'M' or not 1 <= len(index) <= 2400
            or not index.equals(pd.period_range('1964-01', index[-1], freq='M'))
            or tuple(monthly.columns) != FACTORS or not np.isfinite(monthly.to_numpy()).all()):
        raise ValueError('Complete six-factor monthly data starting 1964-01 are required.')
    train, bridge, test = index < pd.Period('1990-01', 'M'), (index >= pd.Period('1990-01', 'M')) & (index < pd.Period('2017-01', 'M')), index >= pd.Period('2017-01', 'M')
    if train.sum() != 312 or bridge.sum() != 324 or test.sum() < 24:
        raise ValueError('Require complete calibration/bridge phases and at least 24 evaluation months.')
    values = np.ascontiguousarray(monthly[list(MIX_FACTORS)].to_numpy())
    frozen = np.cov(values[train], rowvar=False, ddof=1)
    rolling = rolling_covariance(values, 60, 2)
    valid = np.isfinite(rolling).all(axis=(1, 2))
    rolling_minvar = simplex_minimum_variance(shrink_diagonal(rolling[valid]))
    rolling_invvol = inverse_volatility_weights(rolling[valid])
    weights = {}
    for name, (method, ids) in MIX_RULES.items():
        w = np.zeros((len(index), 3))
        if method in {'single', 'equal'}:
            w[:, ids] = 1 / len(ids)
        elif method == 'invvol_frozen':
            w[:, ids] = inverse_volatility_weights(frozen[np.ix_(ids, ids)])
        elif method == 'minvar_frozen':
            w[:] = simplex_minimum_variance(shrink_diagonal(frozen))
        else:
            w[:] = np.nan
            w[valid] = rolling_invvol if method == 'invvol_rolling' else rolling_minvar
        if not np.isfinite(w[bridge | test]).all() or (w[bridge | test] < 0).any() or not np.allclose(w[bridge | test].sum(axis=1), 1, rtol=0, atol=1e-14):
            raise ValueError('Invalid nonnegative mixture weights or insufficient history.')
        weights[name] = w
    return weights, (train, bridge, test), frozen


def mixture_paths(values, weights, trade_bps=10., borrow_bps=100.):
    values, w = np.asarray(values, float), np.asarray(weights, float)
    if (values.ndim != 2 or values.shape != w.shape or values.shape[1] != 3 or not len(values)
            or not np.isfinite([values, w]).all() or (w < 0).any()
            or not np.allclose(w.sum(axis=1), 1, rtol=0, atol=1e-14)
            or not np.isfinite([trade_bps, borrow_bps]).all() or min(trade_bps, borrow_bps) < 0):
        raise ValueError('Invalid mixture input, simplex weights or costs.')
    components = values * w
    gross = components.sum(axis=1)
    changes = 2 * abs(np.diff(np.vstack([np.zeros((1, 3)), w]), axis=0)).sum(axis=1)
    changes[-1] += 2 * abs(w[-1]).sum()
    trade = changes * trade_bps / 10000
    borrow = abs(w).sum(axis=1) * borrow_bps / 10000 / 12
    return gross, gross - trade - borrow, changes, trade, borrow, components


def mixture_summary(values, weights):
    gross, net, changes, trade, borrow, components = mixture_paths(values, weights)
    centered, total = components - components.mean(axis=0), gross - gross.mean()
    denominator = total @ total
    contribution = centered.T @ total / denominator if denominator > (len(gross)-1)*1e-24 else np.full(3, np.nan)
    return {'status': 'retained_exploratory_mixture_not_validated', 'gross': excess_metrics(gross),
        'cost_proxy_adjusted': excess_metrics(net),
        'cost_scenarios': {name: excess_metrics(mixture_paths(values, weights, *c)[1]) for name, c in COSTS.items()},
        'mean_factor_weights': dict(zip(MIX_FACTORS, weights.mean(axis=0).tolist())),
        'annualized_mean_components': dict(zip(MIX_FACTORS, (12 * components.mean(axis=0)).tolist())),
        'realized_variance_contribution': {f: float(v) if np.isfinite(v) else None for f, v in zip(MIX_FACTORS, contribution)},
        'annualized_trade_proxy': float(12 * trade.mean()), 'annualized_borrow_proxy': float(12 * borrow.mean()),
        'mean_gross_target_change': float(changes.mean()),
        'monthly': {'weights': weights.tolist(), 'gross': gross.tolist(), 'cost_proxy_adjusted': net.tolist(), 'gross_target_change': changes.tolist()}}


def descriptive_regression(factors, outputs, columns):
    x = np.column_stack([np.ones(len(factors)), factors[list(columns)].to_numpy()])
    y = np.column_stack(list(outputs.values()))
    coefficients, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank != x.shape[1]:
        return {name: {'status': 'rank_deficient', 'rank': int(rank)} for name in outputs}
    residual = y - x @ coefficients
    centered = y - y.mean(axis=0)
    tss = (centered ** 2).sum(axis=0)
    return {name: {'status': 'descriptive_only', 'annualized_intercept': float(12 * coefficients[0, j]),
        'coefficients': dict(zip(columns, coefficients[1:, j].tolist())),
        'r_squared': float(1 - (residual[:, j] @ residual[:, j]) / tss[j]) if tss[j] > 1e-24 else None,
        'maximum_absolute_residual': float(abs(residual[:, j]).max())} for j, name in enumerate(outputs)}


def run_factor_mixture(monthly, *, repeats=999):
    if not isinstance(repeats, int) or not 99 <= repeats <= 4999:
        raise ValueError('Use 99..4999 bootstrap repetitions.')
    weights, (train, bridge, test), covariance = prepare_mixture_weights(monthly)
    values = monthly[list(MIX_FACTORS)].to_numpy()
    books = {name: mixture_summary(values[test], w[test]) for name, w in weights.items()}
    historical = {name: {k: v for k, v in mixture_summary(values[bridge], w[bridge]).items() if k != 'monthly'} for name, w in weights.items()}
    gross = {name: b['monthly']['gross'] for name, b in books.items()}
    market_size = descriptive_regression(monthly.loc[test], gross, ('Mkt-RF', 'SMB'))
    spanning = descriptive_regression(monthly.loc[test], gross, FACTORS)
    for name, book in books.items():
        book['market_size_regression_gross'], book['ff5_momentum_spanning_gross'] = market_size[name], spanning[name]
    pairs = mixture_pairs()
    managed = np.column_stack([books[a]['monthly']['cost_proxy_adjusted'] for a, _ in pairs])
    baseline = np.column_stack([books[b]['monthly']['cost_proxy_adjusted'] for _, b in pairs])
    sensitivity = {}
    for block in (1, 3, 6):
        result = paired_sharpe_intervals(managed, baseline, repeats=repeats, block_length=block)
        sensitivity[str(block)] = {k: v for k, v in result.items() if k != 'bands'}
        sensitivity[str(block)]['comparisons'] = [{'left': a, 'right': b, 'paired_sharpe_difference': band} for (a, b), band in zip(pairs, result['bands'])]
    comparisons = sensitivity['3']['comparisons']
    for c in comparisons:
        if c['right'] == 'mom':
            books[c['left']]['paired_sharpe_difference_vs_mom'] = c['paired_sharpe_difference']
    trace, digest = mixture_input_trace(monthly)
    return {'kind': 'factor_mixture_study', 'data_kind': 'published_factor_spreads', 'candidate_definitions': mixture_specs(),
        'candidate_count': len(books), 'study_protocol': mixture_protocol(), 'bootstrap_repeats': repeats,
        'reference': 'mom', 'primary_comparison': mixture_protocol()['primary_comparison'], 'books': books,
        'historical_bridge': {'first': '1990-01', 'last': '2016-12', 'months': int(bridge.sum()), 'books': historical},
        'evaluation_first': str(monthly.index[test][0]), 'evaluation_last': str(monthly.index[test][-1]),
        'evaluation_months': [str(m) for m in monthly.index[test]], 'input_trace': trace, 'derived_input_sha256': digest,
        'calibration_covariance': covariance.tolist(),
        'phase_component_correlations': {name: np.corrcoef(values[mask], rowvar=False).tolist() for name, mask in [('calibration', train), ('bridge', bridge), ('evaluation', test)]},
        'comparisons': comparisons, 'block_sensitivity': sensitivity,
        'positive_joint_sharpe_comparisons': [c['left']+' vs '+c['right'] for c in comparisons if c['paired_sharpe_difference']['simultaneous_low_95'] > 0],
        'flags': ['REUSED_PUBLISHED_FACTOR_HISTORY: current revised data and repeatedly observed US market history',
                  'MIXTURE_NOT_NEW_STOCK_ALPHA: published factor exposures and their diversification, not a new standalone stock signal',
                  'COST_PROXIES_EXCLUDE_CONSTITUENT_TRADES: target-weight changes understate unknown underlying implementation costs'],
        'limitations': ['Original value/momentum paper uses different portfolios and international asset classes; this study uses U.S. French factors only.',
                        'RMW is published operating profitability, not the broader Quality Minus Junk signal or a point-in-time stock fundamentals implementation.',
                        'Gross market/SMB regressions describe historical co-movement, not constituent market-cap neutrality. Full spanning regressions are not evidence of a newly discovered alpha.',
                        'Rolling risk weights use matured observations only, but current source revisions are not a historical real-time data feed.',
                        'Inverse-volatility weighting does not generally equalize risk contributions in correlated portfolios. All fixed weak results and costs remain in the record.']}
