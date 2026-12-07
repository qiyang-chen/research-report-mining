"""Independent checks of saved momentum overlay arithmetic; no market downloads."""

import numpy as np
import pandas as pd

from .book_replay import same
from .crash_study import COSTS, RULES
from .crash_data import GROUPS
from .statistics import paired_sharpe_intervals


def _metrics(r):
    mean, sd = float(np.mean(r)), float(np.std(r, ddof=1))
    return {'months': len(r), 'annualized_mean_excess_return': 12 * mean,
            'annualized_volatility': np.sqrt(12) * sd,
            'excess_sharpe': np.sqrt(12) * mean / sd if sd > 1e-12 else None,
            'worst_month': float(min(r))}


def verify_crash_record(record):
    if record.get('kind') != 'momentum_crash_study':
        raise ValueError('Expected a momentum crash study.')
    dates = pd.PeriodIndex(record['evaluation_months'], freq='M')
    n = len(dates)
    if not 24 <= n <= 2400 or not dates.equals(pd.period_range(dates[0], dates[-1], freq='M')):
        raise ValueError('Invalid monthly crash replay calendar.')
    same(str(dates[0]), record['evaluation_first'], 'first month')
    same(str(dates[-1]), record['evaluation_last'], 'last month')
    names = [g + '.' + r for g in GROUPS for r in RULES]
    if set(names) != set(record['books']) or set(names) != set(record['candidate_definitions']):
        raise ValueError('Incomplete fixed momentum family.')
    same(len(names), record['candidate_count'], 'family size')
    repeats = record['config']['bootstrap_repeats']
    if isinstance(repeats, bool) or not isinstance(repeats, int) or not 99 <= repeats <= 4999:
        raise ValueError('Invalid saved repetition count.')

    def array(value):
        a = np.asarray(value, float)
        if a.shape != (n,) or not np.isfinite(a).all():
            raise ValueError('Invalid saved monthly crash trace.')
        return a

    if set(record['base_spreads']) != set(GROUPS):
        raise ValueError('Missing source spread.')
    base = {g: array(record['base_spreads'][g]) for g in GROUPS}
    outputs, weights = {}, {}
    for name in names:
        detail, spec = record['books'][name], record['candidate_definitions'][name]
        group, rule = name.split('.')
        method, lag, signed = RULES[rule]
        same(group, spec['group'], name + '/group')
        same(method, spec['method'], name + '/method')
        same(lag, spec['information_lag_months'], name + '/lag')
        same(signed, spec['allow_reversal'], name + '/signed')
        same(2., spec['cap'], name + '/cap')
        w = weights[name] = array(detail['monthly']['multiplier'])
        if (np.abs(w) > 2).any() or (not signed and (w < 0).any()):
            raise ValueError('Weight violates its fixed constraints.')
        if method == 'static':
            same([1.] * n, w.tolist(), name + '/static')
        changes = np.empty(n)
        previous = 0.
        for i, value in enumerate(w):
            changes[i] = 2 * abs(value - previous)
            previous = value
        changes[-1] += 2 * abs(previous)
        gross = w * base[group]
        adjusted = gross - .001 * changes - .01 * abs(w) / 12
        outputs[name] = adjusted
        for field, values in [('gross', gross), ('cost_proxy_adjusted', adjusted), ('gross_target_change', changes)]:
            same(values.tolist(), array(detail['monthly'][field]).tolist(), name + '/' + field)
        for field, values in [('gross', gross), ('cost_proxy_adjusted', adjusted)]:
            same(_metrics(values), detail[field], name + '/' + field)
        if set(detail['cost_scenarios']) != set(COSTS):
            raise ValueError('Incomplete cost scenarios.')
        for label, (trade, borrow) in COSTS.items():
            r = gross - trade / 10000 * changes - borrow / 10000 / 12 * abs(w)
            same(_metrics(r), detail['cost_scenarios'][label], name + '/' + label)
        summaries = {'mean_multiplier': w.mean(), 'max_absolute_multiplier': abs(w).max(),
            'fraction_reversed': np.mean(w < 0), 'fraction_at_cap': np.mean(abs(w) == 2),
            'mean_gross_target_change': changes.mean(), 'mean_monthly_trade_proxy': .001 * changes.mean(),
            'mean_monthly_borrow_proxy': .01 / 12 * abs(w).mean()}
        for field, value in summaries.items():
            same(float(value), detail[field], name + '/' + field)
    for group in GROUPS:
        signed, nonnegative = group + '.dynamic_signed_lag2', group + '.dynamic_nonnegative_lag2'
        same(np.maximum(weights[signed], 0).tolist(), weights[nonnegative].tolist(), group + '/clipping')
        same(record['books'][signed]['calibration_scale'], record['books'][nonnegative]['calibration_scale'], group + '/shared scale')
    for name, trace in record['monthly_fit_audit'].items():
        predictor, intercept, slope, forecast, count = [array(trace[k]) for k in
            ('predictor', 'intercept', 'slope_on_variance_times_1e4', 'forecast', 'fit_months')]
        same((intercept + slope * predictor).tolist(), forecast.tolist(), name + '/forecast identity')
        if (count < 120).any() or (count != np.floor(count)).any() or not (np.diff(count) == 1).all():
            raise ValueError('Invalid expanding fit count.')
    if set(record['monthly_fit_audit']) != {g+'.lag'+str(lag) for g in GROUPS for lag in (1, 2)}:
        raise ValueError('Missing expanding fit audit.')
    pairs = [(name, name.split('.')[0] + '.static') for name in names if not name.endswith('.static')]
    pairs += [(g+'.dynamic_signed_lag2', g+'.inverse_vol_lag2') for g in GROUPS]
    managed = np.column_stack([outputs[left] for left, _ in pairs])
    reference = np.column_stack([outputs[right] for _, right in pairs])
    if set(record['block_sensitivity']) != {'1', '3', '6'}:
        raise ValueError('Missing block sensitivity.')
    counts = {}
    for block in (1, 3, 6):
        result = paired_sharpe_intervals(managed, reference, repeats=repeats, block_length=block)
        contrasts = [{'left': l, 'right': r, 'paired_sharpe_difference': b} for (l, r), b in zip(pairs, result['bands'])]
        rebuilt = {k: v for k, v in result.items() if k != 'bands'}
        rebuilt['comparisons'] = contrasts
        same(rebuilt, record['block_sensitivity'][str(block)], 'block ' + str(block))
        counts[str(block)] = sum(c['paired_sharpe_difference']['simultaneous_low_95'] > 0 for c in contrasts)
        if block == 3:
            same(contrasts, record['comparisons'], 'primary inference family')
            positive = [c['left']+' vs '+c['right'] for c in contrasts if c['paired_sharpe_difference']['simultaneous_low_95'] > 0]
            same(positive, record['positive_joint_sharpe_comparisons'], 'positive joint set')
            for c in contrasts:
                if c['right'].endswith('.static'):
                    same(c['paired_sharpe_difference'], record['books'][c['left']]['paired_sharpe_difference_vs_static'], 'book interval')
    same(['all_firms.dynamic_signed_lag2', 'all_firms.inverse_vol_lag2'], record['primary_comparison'], 'primary comparison')
    return {'kind': 'offline_crash_replay', 'source_run_id': record.get('run_id'),
            'status': 'derived_trace_consistency_passed', 'books_checked': len(names), 'months_checked': n,
            'monthly_book_rows_checked': n * len(names), 'metric_groups_verified': 5 * len(names),
            'paired_intervals_verified': 3 * len(pairs), 'original_bootstrap_repeats': repeats,
            'positive_joint_comparisons_by_block': counts, 'network_calls': 0, 'is_new_market_validation': False,
            'limitations': ['Checks saved spread arithmetic, signed two-leg cost scenarios, caps, fixed family, forecast identities and original joint intervals.',
                            'Does not reconstruct source returns, calibration-period normalizers, fit coefficients from historical labels, or variance-to-weight mapping; those inputs are not stored.',
                            'Internal consistency does not authenticate source data, demonstrate feasible trading, or create new market evidence.']}
