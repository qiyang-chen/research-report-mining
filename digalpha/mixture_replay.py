"""Independent scalar reconstruction of saved monthly factor mixtures and attribution."""

import hashlib
import json

import numpy as np
import pandas as pd

from .book_replay import same
from .crash_replay import _metrics
from .crash_study import COSTS
from .factor_data import FACTORS
from .factor_mixture import MIX_FACTORS, MIX_RULES, mixture_pairs, mixture_protocol, mixture_specs
from .mixture_reference import reference_mixture_weights
from .statistics import paired_sharpe_intervals


def _paths(values, weights, cost):
    gross, changes, borrow = [], [], []
    previous = np.zeros(3)
    for r, w in zip(values, weights):
        gross.append(float(r @ w))
        changes.append(2*sum(abs(w-previous)))
        borrow.append(sum(abs(w))*cost[1]/10000/12)
        previous = w
    changes[-1] += 2*sum(abs(previous))
    gross, changes, borrow = np.asarray(gross), np.asarray(changes), np.asarray(borrow)
    trade = changes*cost[0]/10000
    return gross, gross-trade-borrow, changes, trade, borrow


def _summary(values, w):
    gross, net, changes, trade, borrow = _paths(values, w, COSTS['base'])
    components = values*w
    covariance = np.cov(np.column_stack([components, gross]), rowvar=False, ddof=1)
    fraction = covariance[:3, -1]/covariance[-1, -1] if covariance[-1, -1] > 1e-24 else np.full(3, np.nan)
    return {'status': 'retained_exploratory_mixture_not_validated', 'gross': _metrics(gross), 'cost_proxy_adjusted': _metrics(net),
        'cost_scenarios': {name: _metrics(_paths(values, w, cost)[1]) for name, cost in COSTS.items()},
        'mean_factor_weights': dict(zip(MIX_FACTORS, w.mean(axis=0).tolist())),
        'annualized_mean_components': dict(zip(MIX_FACTORS, (12*components.mean(axis=0)).tolist())),
        'realized_variance_contribution': {f: float(v) if np.isfinite(v) else None for f, v in zip(MIX_FACTORS, fraction)},
        'annualized_trade_proxy': float(12*trade.mean()), 'annualized_borrow_proxy': float(12*borrow.mean()),
        'mean_gross_target_change': float(changes.mean()),
        'monthly': {'weights': w.tolist(), 'gross': gross.tolist(), 'cost_proxy_adjusted': net.tolist(), 'gross_target_change': changes.tolist()}}


def _regression(frame, y, columns):
    x = np.column_stack([np.ones(len(frame)), frame[list(columns)].to_numpy()])
    b, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank != x.shape[1]:
        return {'status': 'rank_deficient', 'rank': int(rank)}
    residual = y-x@b
    ss = np.sum((y-y.mean())**2)
    return {'status': 'descriptive_only', 'annualized_intercept': float(12*b[0]),
        'coefficients': dict(zip(columns, b[1:].tolist())),
        'r_squared': float(1-(residual@residual)/ss) if ss > 1e-24 else None,
        'maximum_absolute_residual': float(abs(residual).max())}


def verify_factor_mixture(record):
    if record.get('kind') != 'factor_mixture_study':
        raise ValueError('Expected a factor mixture study.')
    same(mixture_specs(), record['candidate_definitions'], 'fixed definitions')
    same(mixture_protocol(), record['study_protocol'], 'fixed protocol')
    if set(record['books']) != set(MIX_RULES) or set(record['historical_bridge']['books']) != set(MIX_RULES):
        raise ValueError('Incomplete mixture family.')
    trace = record['input_trace']
    if set(trace) != {'months', 'columns', 'values'} or trace['columns'] != list(FACTORS):
        raise ValueError('Unexpected monthly factor input schema.')
    index = pd.PeriodIndex(trace['months'], freq='M')
    if not 660 <= len(index) <= 2400 or not index.equals(pd.period_range('1964-01', index[-1], freq='M')):
        raise ValueError('Invalid fixed phase calendar.')
    a = np.asarray(trace['values'], float)
    if a.shape != (len(index), 6) or not np.isfinite(a).all():
        raise ValueError('Incomplete monthly factor input values.')
    digest = hashlib.sha256(json.dumps(trace, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    same(digest, record['derived_input_sha256'], 'derived digest')
    if record.get('data_identity'):
        same(digest, record['data_identity']['derived_input_sha256'], 'source input digest')
    frame = pd.DataFrame(a, index=index, columns=FACTORS)
    values = frame[list(MIX_FACTORS)].to_numpy()
    train, bridge, test = np.arange(len(frame)) < 312, (index >= pd.Period('1990-01', 'M')) & (index < pd.Period('2017-01', 'M')), index >= pd.Period('2017-01', 'M')
    if bridge.sum() != 324 or test.sum() < 24:
        raise ValueError('Incomplete historical phases.')
    same([str(m) for m in index[test]], record['evaluation_months'], 'evaluation calendar')
    same(str(index[test][0]), record['evaluation_first'], 'evaluation first')
    same(str(index[test][-1]), record['evaluation_last'], 'evaluation last')
    same('1990-01', record['historical_bridge']['first'], 'bridge first')
    same('2016-12', record['historical_bridge']['last'], 'bridge last')
    same(324, record['historical_bridge']['months'], 'bridge length')
    same(np.cov(values[train], rowvar=False, ddof=1).tolist(), record['calibration_covariance'], 'frozen covariance')
    for phase, mask in [('calibration', train), ('bridge', bridge), ('evaluation', test)]:
        same(np.corrcoef(values[mask], rowvar=False).tolist(), record['phase_component_correlations'][phase], phase+'/correlation')
    weights = reference_mixture_weights(frame)
    outputs = {}
    for name, w in weights.items():
        rebuilt = _summary(values[test], w[test])
        outputs[name] = np.asarray(rebuilt['monthly']['cost_proxy_adjusted'])
        gross = np.asarray(rebuilt['monthly']['gross'])
        rebuilt['market_size_regression_gross'] = _regression(frame.loc[test], gross, ('Mkt-RF', 'SMB'))
        rebuilt['ff5_momentum_spanning_gross'] = _regression(frame.loc[test], gross, FACTORS)
        same(rebuilt, {k: v for k, v in record['books'][name].items() if k != 'paired_sharpe_difference_vs_mom'}, name)
        historical = _summary(values[bridge], w[bridge]); historical.pop('monthly')
        same(historical, record['historical_bridge']['books'][name], name+'/bridge')
    same(10, record['candidate_count'], 'candidate count')
    same('mom', record['reference'], 'reference')
    same(['vm_equal', 'mom'], record['primary_comparison'], 'primary pair')
    pairs = mixture_pairs()
    managed = np.column_stack([outputs[a] for a, _ in pairs])
    baseline = np.column_stack([outputs[b] for _, b in pairs])
    repeats = record['bootstrap_repeats']
    if not isinstance(repeats, int) or isinstance(repeats, bool) or not 99 <= repeats <= 4999:
        raise ValueError('Invalid original inference count.')
    if set(record['block_sensitivity']) != {'1', '3', '6'}:
        raise ValueError('Missing fixed block sensitivity.')
    counts = {}
    for block in (1, 3, 6):
        result = paired_sharpe_intervals(managed, baseline, repeats=repeats, block_length=block)
        contrasts = [{'left': a, 'right': b, 'paired_sharpe_difference': band} for (a, b), band in zip(pairs, result['bands'])]
        restored = {k: v for k, v in result.items() if k != 'bands'}; restored['comparisons'] = contrasts
        same(restored, record['block_sensitivity'][str(block)], 'block '+str(block))
        counts[str(block)] = sum(c['paired_sharpe_difference']['simultaneous_low_95'] > 0 for c in contrasts)
        if block == 3:
            same(contrasts, record['comparisons'], 'primary joint comparisons')
            same([c['left']+' vs '+c['right'] for c in contrasts if c['paired_sharpe_difference']['simultaneous_low_95'] > 0],
                 record['positive_joint_sharpe_comparisons'], 'positive comparisons')
            for c in contrasts:
                if c['right'] == 'mom':
                    same(c['paired_sharpe_difference'], record['books'][c['left']]['paired_sharpe_difference_vs_mom'], 'book joint interval')
    return {'kind': 'offline_factor_mixture_replay', 'source_run_id': record.get('run_id'),
        'status': 'independent_scalar_allocation_and_trace_consistency_passed', 'input_months': len(frame),
        'evaluation_monthly_book_rows_checked': int(test.sum())*10, 'metric_groups_verified': 100,
        'paired_intervals_verified': 39, 'positive_joint_comparisons_by_block': counts,
        'original_bootstrap_repeats': repeats, 'network_calls': 0, 'is_new_market_validation': False,
        'limitations': ['Independently recomputes rolling covariances and scalar active-face allocations, then costs, component attribution, descriptive regressions and original joint intervals.',
                        'Saved monthly factor inputs remain the source; this does not authenticate public data or reproduce original stock portfolios.',
                        'Internal consistency is not new market evidence, an executable net return, or a claim of new stock alpha.']}
