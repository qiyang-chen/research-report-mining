"""Fixed calendar-seasonality controls on published U.S. industry portfolios."""
import hashlib
import json

import numpy as np
import pandas as pd

from .metrics import rank_ic_array
from .monthly_ledger import monthly_book
from .seasonality_data import validate_monthly
from .seasonality_signals import NAMES, seasonal_targets
from .studentized_shared import book_inference_grid

COSTS = {'frictionless': (0, 0), 'base': (10, 100), 'stress': (25, 300)}
METHODS = {'legacy_b3': {'type': 'unstudentized', 'block_length': 3, 'hac_lags': None},
           'legacy_b12': {'type': 'unstudentized', 'block_length': 12, 'hac_lags': None},
           'studentized_b12_l6': {'type': 'studentized', 'block_length': 12, 'hac_lags': 6},
           'studentized_b24_l12': {'type': 'studentized', 'block_length': 24, 'hac_lags': 12}}


def seasonality_pairs():
    return [(name, NAMES[0]) for name in NAMES[1:]] + [
        ('seasonal_gap20', 'seasonal20'), ('seasonal_residual20', 'seasonal_gap20'),
        ('momentum_seasonal_blend', 'seasonal_residual20')]


def seasonality_specs():
    formulas = ['Product of (1+r) at lags 2..12 minus 1.',
        'Mean returns at lags 12,24,...,60.', 'Mean returns at lags 12,24,...,240.',
        'Negative mean returns at nonannual lags in 2..240.',
        'Annual-lag mean minus nonannual-lag mean within 2..60.',
        'Annual-lag mean minus nonannual-lag mean within 2..240.',
        'Residual of centered unit-gross seasonal_gap20 ranks on momentum ranks and trailing volatility ranks; normalize residual once, without re-ranking.',
        'Equal average of momentum and residual-seasonality target vectors, rescaled to gross one.']
    return {name: {'formula': formula, 'source_ids': ['us_calendar_seasonality', 'french_49_industry_monthly'],
            'catalog_id': 'industry_calendar_seasonality', 'parent': None if name == NAMES[0] else NAMES[0],
            'fidelity': 'Industry proxy with project-defined ranks and controls; not stock-decile paper replication.',
            'role': 'reference' if name == NAMES[0] else 'fixed_candidate'} for name, formula in zip(NAMES, formulas)}


def seasonality_protocol(repeats=1999):
    if type(repeats) is not int or not 99 <= repeats <= 4999:
        raise ValueError('Use 99..4999 bootstrap repetitions.')
    return {'input_start': '1969-07', 'source_start_reason': 'Hlth is missing in January-June 1969; fixed full-universe start chosen before performance evaluation.',
        'development': ['1990-01', '2016-12'], 'evaluation_start': '2017-01',
        'selection': 'None; all eight books, ten pairs and three costs fixed before evaluation.',
        'primary_comparison': ['momentum_seasonal_blend', 'momentum_12_2'],
        'contrasts': [list(pair) for pair in seasonality_pairs()],
        'inference_methods': {name: dict(method) for name, method in METHODS.items()},
        'primary_method': 'studentized_b12_l6', 'bootstrap_repeats': repeats, 'seed': 311,
        'signal_timing': 'Weights for month t use returns only through t-2; annual lags begin t-12. Warmup 240 complete months.',
        'score_precision': 'Before ranking, round scores to 12 decimal places; average ranks for ties. Cash when centered gross <=1e-12.',
        'residual_control': 'Volatility uses sample std of t-13..t-2. Centered ranks; pseudoinverse rcond=1e-12. This removes formation rank-control exposure, not market beta or stock size exposure.',
        'gross_constraint': 'Dollar neutral, gross<=1 at each monthly rebalance. Blend is rescaled to gross one; this can amplify component weights relative to an unscaled blend.',
        'cost_scenarios': {k: {'trade_bps': v[0], 'annual_short_borrow_bps': v[1]} for k,v in COSTS.items()},
        'accounting': 'Funded unit NAV. Pretrade-NAV target positions; cost on actual drifted-position changes, cash earns realized RF, short target notional pays annual borrow/12. Last month liquidates drifted positions. Development and evaluation start independently flat.',
        'inference_scope': 'Four fixed joint families across ten pairs; primary b12/l6 chosen before evaluation, other methods sensitivity only. No across-project selection correction or guarantee of market coverage.',
        'annual_dependence': 'A 24-month block/HAC12 sensitivity is fixed before observing market performance because annual lags may induce annual dependence. Prior IID/AR1 calibration does not validate this case; 117 months provide few 24-month blocks.',
        'source_paper': 'https://w4.stern.nyu.edu/finance/docs/pdfs/Seminars/063f-sadka.pdf',
        'paper_relation': 'Annual/nonannual lag mechanism inspired by Heston/Sadka U.S. stock research. Horizon pooling, residuals, ranks, blend and industry universe are project adaptations.'}


def pack_inputs(frame):
    validate_monthly(frame)
    trace = {'months': [str(m) for m in frame.index], 'columns': list(frame.columns), 'values': frame.to_numpy().tolist()}
    digest = hashlib.sha256(json.dumps(trace, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    return trace, digest


def _regression(y, factors):
    x = np.column_stack((np.ones(len(y)), factors))
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    error = y-x@beta
    return {'annualized_intercept': float(beta[0]*12), 'loadings': beta[1:].tolist(),
            'residual_monthly_std': float(np.std(error, ddof=1)),
            'interpretation': 'Descriptive full-evaluation FF3+Mom regression, not tradable residual returns or a causal alpha test.'}


def run_seasonality_study(frame, *, repeats=1999):
    validate_monthly(frame)
    protocol = seasonality_protocol(repeats)
    pos, weights = seasonal_targets(frame.iloc[:, :49].to_numpy())
    dates = frame.index[pos]
    dev = np.flatnonzero((dates >= '1990-01') & (dates < '2017-01'))
    evaluation = np.flatnonzero(dates >= '2017-01')
    if len(dev) != 324 or len(evaluation) < 24:
        raise ValueError('Require full 1990-2016 development and at least 24 evaluation months.')
    returns = frame.iloc[pos, :49].to_numpy()
    riskfree = frame['RF'].iloc[pos].to_numpy()
    eval_returns, dev_returns = returns[evaluation], returns[dev]
    eval_rf, dev_rf = riskfree[evaluation], riskfree[dev]
    eval_factors = frame.loc[dates[evaluation], ['Mkt-RF','SMB','HML','Mom']].to_numpy()
    books, development = {}, {}
    for name in NAMES:
        costs = {}
        for cost, (trade, borrow) in COSTS.items():
            costs[cost] = monthly_book(eval_returns, eval_rf, weights[name][evaluation], trade_bps=trade, borrow_bps=borrow)
        development[name] = monthly_book(dev_returns, dev_rf, weights[name][dev], trade_bps=10, borrow_bps=100)['metrics']
        base = costs['base']
        if development[name] is None or any(v['metrics'] is None for v in costs.values()):
            raise ValueError('A seasonal research book became bankrupt; inference on truncated paths is disallowed.')
        ic = [rank_ic_array(w, r) for w, r in zip(weights[name][evaluation], eval_returns)]
        finite_ic = [v for v in ic if v is not None and np.isfinite(v)]
        books[name] = {'cost_scenarios': costs, 'metrics': base['metrics'],
            'rank_ic': {'monthly': ic, 'valid_months': len(finite_ic), 'mean': float(np.mean(finite_ic)) if finite_ic else None, 'inference': 'descriptive_only'},
            'target_diagnostics': {'maximum_abs_weight': float(np.max(np.abs(weights[name][evaluation]))),
                'maximum_abs_net': float(np.max(np.abs(weights[name][evaluation].sum(axis=1)))),
                'mean_gross': float(np.mean(np.abs(weights[name][evaluation]).sum(axis=1)))},
            'risk_regression': _regression(np.array([r['excess_return'] for r in base['periods']]), eval_factors)}
    pair_indices = [(NAMES.index(a), NAMES.index(b)) for a,b in seasonality_pairs()]
    net = np.column_stack([[row['excess_return'] for row in books[name]['cost_scenarios']['base']['periods']] for name in NAMES])
    inference = book_inference_grid(net, pair_indices, METHODS, repeats=repeats, seed=311)
    for name, band in zip(NAMES[1:], inference['studentized_b12_l6']['bands'][:7]):
        books[name]['paired_sharpe_difference'] = band
    trace, digest = pack_inputs(frame)
    return {'kind': 'industry_seasonality_study', 'data_kind': 'public_us_industry_research_portfolios',
        'protocol': protocol, 'candidate_definitions': seasonality_specs(), 'reference': NAMES[0],
        'primary_comparison': NAMES[-1], 'evaluation_months': [str(d) for d in dates[evaluation]],
        'books': books, 'development': development, 'inference': inference,
        'input_trace': trace, 'input_sha256': digest,
        'positive_joint_comparisons': [list(pair) for pair, band in zip(seasonality_pairs(), inference['studentized_b12_l6']['bands']) if band['simultaneous_low_95'] > 0],
        'limitations': ['Current-vintage industry portfolios are not investable securities or original stock-decile replications; no historical stock universe, size-neutrality, liquidity or capacity certification.',
            'Only monthly aggregate borrow and trading scenarios are available. Underlying constituent turnover, borrow availability, margin, tax and intra-month insolvency are unknown.',
            'Historical return predictors through t-2 permit formation before the entry month in this model. Source vintage and publication availability are not certified.',
            'Evaluation uses repeatedly observed U.S. history. New formulas and joint intervals do not create an untouched holdout or validate tradable alpha.',
            'Monthly Sharpe times sqrt(12) is not a serial-dependence-adjusted annual Sharpe; inference remains experimental.',
            'The 24-month block/HAC12 sensitivity considers annual dependence but has not been calibrated for this process; longer blocks and observed positive intervals do not certify coverage.',
            'Only the compact monthly input slice and derived book evidence are retained; downloaded ZIP and CSV payloads stay in memory.']}
