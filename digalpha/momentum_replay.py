"""Independent full-refit replay from the small saved monthly research input trace."""

from dataclasses import asdict
import hashlib
import json

import numpy as np
import pandas as pd

from .book_replay import same
from .crash_benchmark import refit_forecasts
from .crash_replay import _metrics
from .crash_study import COSTS
from .momentum_extension import extension_config, extension_pairs, extension_protocol, extension_specs
from .statistics import paired_sharpe_intervals


def _costs(y, w, trade_bps=10., borrow_bps=100.):
    changes = np.array([2 * abs(w[0]), *[2 * abs(w[i] - w[i-1]) for i in range(1, len(w))]])
    changes[-1] += 2 * abs(w[-1])
    gross = y * w
    trade = changes * trade_bps / 10000
    borrow = abs(w) * borrow_bps / 10000 / 12
    return gross, gross - trade - borrow, changes, trade, borrow


def _book(y, w):
    gross, net, changes, trade, borrow = _costs(y, w)
    return {'status': 'retained_postpublication_history_not_validated', 'gross': _metrics(gross),
        'cost_proxy_adjusted': _metrics(net), 'mean_multiplier': float(w.mean()),
        'max_absolute_multiplier': float(abs(w).max()), 'fraction_reversed': float(np.mean(w < 0)),
        'fraction_at_cap': float(np.mean(abs(w) == 2)), 'mean_gross_target_change': float(changes.mean()),
        'mean_monthly_trade_proxy': float(trade.mean()), 'mean_monthly_borrow_proxy': float(borrow.mean()),
        'cost_scenarios': {name: _metrics(_costs(y, w, *cost)[1]) for name, cost in COSTS.items()},
        'monthly': {'multiplier': w.tolist(), 'gross': gross.tolist(), 'cost_proxy_adjusted': net.tolist(),
                    'gross_target_change': changes.tolist()}}


def verify_momentum_extension(record):
    if record.get('kind') != 'monthly_momentum_extension':
        raise ValueError('Expected a monthly momentum extension.')
    repeats = record['config']['bootstrap_repeats']
    config = extension_config(repeats); config.validate()
    same(asdict(config), record['config'], 'fixed config')
    same(extension_protocol(), record['study_protocol'], 'fixed protocol')
    definitions = extension_specs()
    same(definitions, record['candidate_definitions'], 'fixed definitions')
    if set(record['books']) != set(definitions):
        raise ValueError('Incomplete fixed extension family.')
    trace = record['input_trace']
    if set(trace) != {'months', 'wml', 'market_24m', 'market_variance', 'variance6', 'variance12'}:
        raise ValueError('Incomplete monthly input trace.')
    dates = pd.PeriodIndex(trace['months'], freq='M')
    n = len(dates)
    if not 240 <= n <= 2400 or not dates.equals(pd.period_range(dates[0], dates[-1], freq='M')):
        raise ValueError('Invalid monthly input calendar.')
    digest = hashlib.sha256(json.dumps(trace, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    same(digest, record['derived_input_sha256'], 'derived input digest')
    if record.get('data_identity'):
        same(digest, record['data_identity']['derived_input_sha256'], 'plan/source input digest')

    def array(key, warmup=False):
        values = np.asarray(trace[key], float)
        if values.shape != (n,) or np.isinf(values).any():
            raise ValueError('Invalid monthly input vector.')
        valid = np.isfinite(values)
        if not valid.any() or (not warmup and not valid.all()) or not valid[np.flatnonzero(valid)[0]:].all():
            raise ValueError('Only leading missing input warmup is permitted.')
        return values

    y = array('wml')
    market, market_var = array('market_24m', True), array('market_variance', True)
    if (market_var[np.isfinite(market_var)] <= 0).any() or (market[np.isfinite(market)] <= -1).any():
        raise ValueError('Invalid market feature.')
    variance = {}
    for window in (6, 12):
        saved = array('variance'+str(window), True)
        values = np.full(n, np.nan)
        for t in range(window - 1, n):
            values[t] = np.var(y[t-window+1:t+1], ddof=1)
        if not np.array_equal(np.isnan(values), np.isnan(saved)) or (values[window-1:] <= 0).any():
            raise ValueError('Invalid monthly variance warmup or degenerate risk.')
        same(values[window-1:].tolist(), saved[window-1:].tolist(), 'independent risk '+str(window))
        variance[window] = values
    train = (dates >= pd.Period('1950-01', 'M')) & (dates < pd.Period('1990-01', 'M'))
    bridge = (dates >= pd.Period('1990-01', 'M')) & (dates < pd.Period('2017-01', 'M'))
    test = dates >= pd.Period('2017-01', 'M')
    if train.sum() != 480 or bridge.sum() != 324 or test.sum() < 24:
        raise ValueError('Fixed historical phase calendar is incomplete.')
    same([str(m) for m in dates[test]], record['evaluation_months'], 'evaluation months')
    same(str(dates[test][0]), record['evaluation_first'], 'evaluation first')
    same(str(dates[test][-1]), record['evaluation_last'], 'evaluation last')
    same('1990-01', record['historical_bridge']['first'], 'bridge first')
    same('2016-12', record['historical_bridge']['last'], 'bridge last')
    same(324, record['historical_bridge']['months'], 'bridge months')
    if set(record['historical_bridge']['books']) != set(definitions):
        raise ValueError('Incomplete historical bridge family.')
    predictors, predictions = {}, {}
    for lag in (1, 2):
        known = np.where(np.isfinite(market), (market < 0) * market_var * 1e4, np.nan)
        x = predictors[lag] = np.r_[np.full(lag, np.nan), known[:-lag]]
        predictions[lag] = refit_forecasts(y, x, lag)
    net_by_name = {}
    for name, spec in definitions.items():
        lag = spec['information_lag_months']
        if name == 'static':
            raw = np.ones(n)
        else:
            risk = np.r_[np.full(lag, np.nan), variance[spec['risk_months']][:-lag]]
            raw = (1 / np.sqrt(risk) if spec['method'] == 'inverse_vol' else
                   1 / risk if spec['method'] == 'inverse_variance' else predictions[lag] / risk)
        if not np.isfinite(raw[train | bridge | test]).all():
            raise ValueError('Incomplete causal history in a required phase.')
        scale = float(y[train].std(ddof=1) / (y[train] * raw[train]).std(ddof=1)) if name != 'static' else 1.
        weight = np.clip(scale * raw, -2 if spec['allow_reversal'] else 0, 2)
        rebuilt = _book(y[test], weight[test])
        net_by_name[name] = np.asarray(rebuilt['monthly']['cost_proxy_adjusted'])
        rebuilt['calibration_scale'] = scale
        rebuilt['calibration_in_sample_gross'] = _metrics(y[train] * weight[train])
        saved = record['books'][name]
        same(rebuilt, {k: v for k, v in saved.items() if k != 'paired_sharpe_difference_vs_static'}, name)
        historical = _book(y[bridge], weight[bridge])
        historical.pop('monthly')
        same(historical, record['historical_bridge']['books'][name], name+'/bridge')
    same(11, record['candidate_count'], 'candidate count')
    same('static', record['reference'], 'reference')
    same(extension_protocol()['primary_comparison'], record['primary_comparison'], 'primary pair')
    pairs = extension_pairs()
    managed = np.column_stack([net_by_name[a] for a, _ in pairs])
    baseline = np.column_stack([net_by_name[b] for _, b in pairs])
    if set(record['block_sensitivity']) != {'1', '3', '6'}:
        raise ValueError('Missing block sensitivity.')
    counts = {}
    for block in (1, 3, 6):
        inference = paired_sharpe_intervals(managed, baseline, repeats=repeats, block_length=block)
        contrasts = [{'left': a, 'right': b, 'paired_sharpe_difference': band} for (a, b), band in zip(pairs, inference['bands'])]
        restored = {k: v for k, v in inference.items() if k != 'bands'}
        restored['comparisons'] = contrasts
        same(restored, record['block_sensitivity'][str(block)], 'block '+str(block))
        counts[str(block)] = sum(c['paired_sharpe_difference']['simultaneous_low_95'] > 0 for c in contrasts)
        if block == 3:
            same(contrasts, record['comparisons'], 'original comparisons')
            same([c['left']+' vs '+c['right'] for c in contrasts if c['paired_sharpe_difference']['simultaneous_low_95'] > 0],
                 record['positive_joint_sharpe_comparisons'], 'positive comparisons')
            for c in contrasts:
                if c['right'] == 'static':
                    same(c['paired_sharpe_difference'], record['books'][c['left']]['paired_sharpe_difference_vs_static'], 'book interval')
    return {'kind': 'offline_momentum_extension_replay', 'source_run_id': record.get('run_id'),
        'status': 'derived_inputs_and_full_refit_consistency_passed', 'input_months': n,
        'evaluation_monthly_book_rows_checked': int(test.sum()) * 11, 'metric_groups_verified': 121,
        'paired_intervals_verified': 42, 'positive_joint_comparisons_by_block': counts, 'network_calls': 0,
        'is_new_market_validation': False, 'original_bootstrap_repeats': repeats,
        'reconstructed': ['Monthly 6/12 risk estimates using independent window variances',
                          'Causal means using full least-squares refits rather than incremental sufficient statistics',
                          'Frozen 1950-1989 scales, all multipliers/caps, each cost scenario and bridge/evaluation metrics',
                          'All original 1/3/6-month paired confidence intervals'],
        'limitations': ['The small saved monthly inputs are the evidence source; source authenticity and daily market-feature construction are not independently reconstructed.',
                        'Numerical replay does not establish feasible trading, causal economic interpretation or new holdout evidence.']}
