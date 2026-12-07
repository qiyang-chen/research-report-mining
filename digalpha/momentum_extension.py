"""Fixed post-publication monthly momentum-risk adaptation and full monthly provenance."""

from dataclasses import asdict
import hashlib
import json

import numpy as np
import pandas as pd

from .crash_study import CrashConfig, COSTS, RULES, prepare_crash_weights, spread_cost_proxy
from .momentum_monthly import RISK_GROUPS
from .statistics import paired_sharpe_intervals
from .volatility import excess_metrics


def extension_config(repeats=999):
    return CrashConfig(calibration_start='1950-01', calibration_end='1990-01',
                       evaluation_start='2017-01', bootstrap_repeats=repeats)


def extension_specs():
    result = {'static': {'method': 'static', 'risk_months': None, 'information_lag_months': 2,
                        'allow_reversal': False, 'cap': 2., 'parent': None}}
    for group, window in zip(RISK_GROUPS, (6, 12)):
        for name, (method, lag, signed) in RULES.items():
            if method != 'static':
                result[group+'.'+name] = {'method': method, 'risk_months': window,
                    'information_lag_months': lag, 'allow_reversal': signed, 'cap': 2., 'parent': 'static'}
    for definition in result.values():
        definition.update({'source_ids': ['us_momentum_crashes', 'french_monthly_momentum'],
            'catalog_id': 'momentum_monthly_risk',
            'formula': 'Official monthly D10-D1; lagged sample variance of this same spread over 6 or 12 months. Dynamic mean = expanding OLS on intercept and lagged bear24m*marketExcessVariance126*1e4. Scale frozen using 1950-1989 returns, then cap.',
            'fidelity': 'Monthly-risk project adaptation, not the paper daily-variance strategy. Daily-formed French momentum is not used. Revised historical data; post-publication dates do not imply untouched market history.'})
    return result


def extension_pairs():
    pairs = [(name, 'static') for name in extension_specs() if name != 'static']
    pairs += [(g+'.dynamic_signed_lag2', g+'.'+reference) for g in RISK_GROUPS
              for reference in ('inverse_vol_lag2', 'inverse_variance_lag2')]
    return pairs


def extension_protocol():
    return {'selection': 'None. One static reference and ten fixed overlays; fourteen paired contrasts.',
        'primary_comparison': ['monthly6.dynamic_signed_lag2', 'monthly6.inverse_vol_lag2'],
        'paired_contrasts': [list(p) for p in extension_pairs()],
        'calibration': '1950-01 through 1989-12 only; fixed volatility scale is never recalibrated for the 2017 evaluation boundary.',
        'historical_bridge': '1990-01 through 2016-12 descriptive summaries only; not used to select window, model, sign, cap or cost scenario.',
        'evaluation': '2017-01 onward, following 2016 paper publication. Current revised historical data and reused US market history; not a newly collected holdout.',
        'risk': '6 or 12 complete calendar months of the SAME monthly-formed WML spread; sample variance with ddof=1. Market predictor still uses 126 daily market excess returns and 24 monthly total returns.',
        'timing': 'lag2 features and usable regression labels both end at t-2. lag1 sibling is theoretical month-end information, not demonstrated attainable close fills.',
        'fitting': 'Expanding OLS, minimum 120 matured labels, intercept and bear24m*marketVariance126*1e4. Initial missing features are warmup; no internal fills.',
        'risk_scaling': 'Calibration gross volatility matched before clipping; multiplier 1 has +1/-1 legs (gross 2), cap absolute multiplier 2 permits gross 4.',
        'inference': 'All fourteen paired Sharpe differences jointly covered at fixed 3-month circular block; fixed 1/6-month sensitivity also retained.',
        'cost_scenarios': {k: {'trade_bps_per_gross_target_change': v[0], 'annual_borrow_bps_per_short_exposure': v[1]} for k, v in COSTS.items()},
        'accounting': 'Zero-investment spread and illustrative costs, no RF subtraction or geometric NAV. Each phase includes its own initial/final target exposure changes.',
        'reproduction': 'Keep a small monthly derived input trace to independently refit means, scales, weights, costs and original intervals offline. No raw daily or stock data.'}


def pack_extension_inputs(spread, features):
    if not np.isfinite(spread.to_numpy()).all() or any(np.isinf(f.to_numpy()).any() for f in features.values()):
        raise ValueError('Monthly outcomes must be finite; feature infinity cannot become missing warmup.')
    if not all(f.index.equals(spread.index) for f in features.values()):
        raise ValueError('Monthly inputs must align exactly.')
    a, b = features['monthly6'], features['monthly12']
    if not a[['market_24m', 'market_variance']].equals(b[['market_24m', 'market_variance']]):
        raise ValueError('Both variance windows must use identical market features.')
    def values(series):
        return [float(x) if np.isfinite(x) else None for x in series]
    trace = {'months': [str(m) for m in spread.index], 'wml': values(spread),
        'market_24m': values(a['market_24m']), 'market_variance': values(a['market_variance']),
        'variance6': values(a['momentum_variance']), 'variance12': values(b['momentum_variance'])}
    digest = hashlib.sha256(json.dumps(trace, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    return trace, digest


def summarize_extension_book(y, w):
    gross, adjusted, changes, trade, borrow = spread_cost_proxy(y, w)
    return {'status': 'retained_postpublication_history_not_validated', 'gross': excess_metrics(gross),
        'cost_proxy_adjusted': excess_metrics(adjusted), 'mean_multiplier': float(w.mean()),
        'max_absolute_multiplier': float(abs(w).max()), 'fraction_reversed': float(np.mean(w < 0)),
        'fraction_at_cap': float(np.mean(abs(w) == 2)), 'mean_gross_target_change': float(changes.mean()),
        'mean_monthly_trade_proxy': float(trade.mean()), 'mean_monthly_borrow_proxy': float(borrow.mean()),
        'cost_scenarios': {label: excess_metrics(spread_cost_proxy(y, w, *cost)[1]) for label, cost in COSTS.items()},
        'monthly': {'multiplier': w.tolist(), 'gross': gross.tolist(), 'cost_proxy_adjusted': adjusted.tolist(),
                    'gross_target_change': changes.tolist()}}


def run_momentum_extension(spread, features, *, repeats=999):
    config = extension_config(repeats)
    monthly = pd.DataFrame({group: spread for group in RISK_GROUPS})
    train, test, all_weights, constants, fits = prepare_crash_weights(monthly, features, config, groups=RISK_GROUPS)
    bridge = (spread.index >= pd.Period('1990-01', 'M')) & (spread.index < pd.Period('2017-01', 'M'))
    if bridge.sum() != 324 or train.sum() != 480:
        raise ValueError('The fixed protocol requires complete 1950-1989 calibration and 1990-2016 historical bridge.')
    weights = {'static': all_weights['monthly6.static'],
               **{name: w for name, w in all_weights.items() if not name.endswith('.static')}}
    books, bridge_books = {}, {}
    y = spread.to_numpy()
    for name, w in weights.items():
        book = books[name] = summarize_extension_book(y[test], w[test])
        book['calibration_scale'] = constants[name] if name != 'static' else 1.
        book['calibration_in_sample_gross'] = excess_metrics(y[train] * w[train])
        descriptive = summarize_extension_book(y[bridge], w[bridge])
        bridge_books[name] = {k: v for k, v in descriptive.items() if k != 'monthly'}
    pairs = extension_pairs()
    managed = np.column_stack([books[l]['monthly']['cost_proxy_adjusted'] for l, _ in pairs])
    base = np.column_stack([books[r]['monthly']['cost_proxy_adjusted'] for _, r in pairs])
    sensitivity = {}
    for block in (1, 3, 6):
        bands = paired_sharpe_intervals(managed, base, repeats=repeats, block_length=block)
        sensitivity[str(block)] = {k: v for k, v in bands.items() if k != 'bands'}
        sensitivity[str(block)]['comparisons'] = [{'left': l, 'right': r, 'paired_sharpe_difference': b}
                                                for (l, r), b in zip(pairs, bands['bands'])]
    comparisons = sensitivity['3']['comparisons']
    for c in comparisons:
        if c['right'] == 'static':
            books[c['left']]['paired_sharpe_difference_vs_static'] = c['paired_sharpe_difference']
    trace, digest = pack_extension_inputs(spread, features)
    return {'kind': 'monthly_momentum_extension', 'data_kind': 'published_portfolio_spreads',
        'config': asdict(config), 'study_protocol': extension_protocol(), 'candidate_definitions': extension_specs(),
        'candidate_count': len(books), 'books': books, 'reference': 'static',
        'primary_comparison': extension_protocol()['primary_comparison'], 'comparisons': comparisons,
        'block_sensitivity': sensitivity, 'positive_joint_sharpe_comparisons': [c['left']+' vs '+c['right'] for c in comparisons
                                                if c['paired_sharpe_difference']['simultaneous_low_95'] > 0],
        'evaluation_first': str(spread.index[test][0]), 'evaluation_last': str(spread.index[test][-1]),
        'evaluation_months': [str(m) for m in spread.index[test]], 'input_trace': trace, 'derived_input_sha256': digest,
        'historical_bridge': {'first': '1990-01', 'last': '2016-12', 'months': int(bridge.sum()), 'books': bridge_books},
        'flags': ['POST_PUBLICATION_NOT_FRESH: calendar follows publication, but revised US history was already observed',
                  'MONTHLY_VARIANCE_ADAPTATION: daily-formed momentum portfolios are intentionally not mixed with monthly outcomes',
                  'PROXY_COSTS_ONLY: published deciles do not reveal constituent turnover, capacity or true shorting costs'],
        'limitations': ['No rule or window is selected from evaluation results; twelve-month risk is a fixed sensitivity family, not an optimized alternative.',
                        'Published post-2016 dates do not imply a causal strategy was deployed then. Source revisions and portfolio history are not point-in-time archives.',
                        'The monthly variance estimate uses only six or twelve observations and can be noisy; the fixed cap is a project choice.',
                        'Monthly input traces support numerical/model replay, not authentication of the public source or feasible constituent trading.']}
