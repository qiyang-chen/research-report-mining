"""Predeclared causal market hedges of size-conditioned momentum at fixed gross exposure."""

import numpy as np
import pandas as pd

from .factor_mixture import descriptive_regression
from .mixture_weights import rolling_covariance
from .size_momentum import size_masks
from .statistics import paired_sharpe_intervals
from .volatility import excess_metrics

GROUPS = ('balanced', 'small', 'big')
METHODS = ('unhedged', 'frozen', 'rolling60_lag2')
HEDGE_COSTS = {'frictionless': (0, 0, 0), 'base': (10, 100, 50), 'stress': (25, 300, 150)}


def hedge_specs():
    return {g+'.'+m: {'size_group': g, 'method': m, 'source_ids': ['us_momentum_crashes', 'french_size_momentum'],
        'catalog_id': 'size_momentum_market_hedge', 'parent': None if m == 'unhedged' else g+'.unhedged',
        'formula': 'b=cov(W-L,Mkt-RF)/var(Mkt-RF); w=2/(2+abs(b)); h=-b*w; gross spread=w*(W-L)+h*(Mkt-RF). Unhedged b=0; frozen 1964-1989 or trailing 60 months ending t-2.',
        'fidelity': 'Monthly aggregate-market-risk adaptation, not original paper daily betas, individual-stock hedging or a new stock alpha.'}
        for g in GROUPS for m in METHODS}


def hedge_pairs():
    return [(g+'.'+m, g+'.unhedged') for g in GROUPS for m in METHODS[1:]] + [(g+'.rolling60_lag2', g+'.frozen') for g in GROUPS]


def hedge_protocol():
    return {'selection': 'None; nine books and nine contrasts fixed before evaluation.',
        'primary_comparison': ['balanced.rolling60_lag2', 'balanced.frozen'], 'paired_contrasts': [list(p) for p in hedge_pairs()],
        'calibration': '1964-01 through 1989-12, 312 months; frozen hedge coefficients only. No strategy return selection.',
        'bridge': '1990-01 through 2016-12, descriptive only; frozen estimates available at first bridge month t-1.',
        'evaluation': '2017-01 onward, reused revised market history; not new holdout evidence.',
        'rolling_information': 'Exactly 60 monthly observations ending t-2. Never use contemporaneous or forward realized beta to choose weights.',
        'exposure': 'Momentum multiplier w>=0 and market-excess multiplier h satisfy 2*w+abs(h)=2 before unknown stock/market overlap. Cash financing is implicit in Mkt-RF.',
        'beta_estimation': 'Univariate sample covariance/variance with an intercept. No shrinkage, fitted window or variance floor; zero variance is an error. Balanced beta is the average of small/big spread betas.',
        'costs': {name: {'trade_bps': v[0], 'annual_short_borrow_bps': v[1], 'annual_long_market_financing_spread_bps': v[2]} for name, v in HEDGE_COSTS.items()},
        'cost_accounting': 'Trade on 2*abs(delta w)+abs(delta h), including entry/final exit. Short exposure w+max(-h,0); additional long-market financing spread max(h,0), divided by 12. RF already appears in Mkt-RF; no second RF subtraction.',
        'primary_inference': 'Nine paired base-cost Sharpe contrasts with joint circular blocks 3 months; fixed 1/6-month sensitivity.',
        'diagnostics': 'Winner/loser rolling and frozen market betas, market-hedge return contribution and descriptive realized market/SMB regression. A market allocation is not itself new stock alpha.',
        'storage': 'Reference the exact SHA256-verified neighboring size-momentum source report and its derived input digest; do not copy the monthly input matrix.',
        'implementation_limits': 'Published groups rebalance internally. Target-change proxies omit stock turnover, actual short access, margin and constituent overlap. Not a funded NAV or a claim of executable beta neutrality.'}


def hedge_inputs(frame):
    size_masks(frame)
    index = frame.index
    masks = {'calibration': index < pd.Period('1990-01', 'M'),
             'bridge': (index >= pd.Period('1990-01', 'M')) & (index < pd.Period('2017-01', 'M')),
             'evaluation': index >= pd.Period('2017-01', 'M')}
    market, rf = frame['Mkt-RF'].to_numpy(), frame['RF'].to_numpy()
    spreads, leg_beta, frozen_legs = {}, {}, {}
    for g in ('small', 'big'):
        winner, loser = frame['vw_'+g+'_high'].to_numpy()-rf, frame['vw_'+g+'_low'].to_numpy()-rf
        spreads[g] = winner-loser
        a = np.column_stack([winner, loser, market])
        frozen = np.cov(a[masks['calibration']], rowvar=False, ddof=1)
        rolling = rolling_covariance(a, 60, 2)
        valid = np.isfinite(rolling).all(axis=(1, 2))
        if frozen[2, 2] <= 0 or (rolling[valid, 2, 2] <= 0).any():
            raise ValueError('Market variance must be positive; no hedge variance floor.')
        frozen_legs[g] = frozen[:2, 2]/frozen[2, 2]
        leg_beta[g] = np.full((len(frame), 2), np.nan)
        leg_beta[g][valid] = rolling[valid, :2, 2]/rolling[valid, 2, 2, None]
    spreads['balanced'] = .5*(spreads['small']+spreads['big'])
    frozen_legs['balanced'] = .5*(frozen_legs['small']+frozen_legs['big'])
    leg_beta['balanced'] = .5*(leg_beta['small']+leg_beta['big'])
    weights = {}
    active = masks['bridge'] | masks['evaluation']
    for g in GROUPS:
        for method in METHODS:
            beta = np.zeros(len(frame)) if method == 'unhedged' else np.full(len(frame), frozen_legs[g][0]-frozen_legs[g][1]) if method == 'frozen' else leg_beta[g][:, 0]-leg_beta[g][:, 1]
            w = 2/(2+abs(beta)); h = -beta*w
            weights[g+'.'+method] = np.column_stack([w, h])
            weights[g+'.'+method][~active] = np.nan  # Frozen calibration is not a traded historical path.
            if not np.isfinite(weights[g+'.'+method][active]).all():
                raise ValueError('Nonfinite historical market hedge.')
    return spreads, market, weights, masks, leg_beta, frozen_legs


def hedge_paths(spread, market, weights, cost):
    w, h = weights.T
    changes = np.abs(np.diff(np.vstack([np.zeros(2), weights]), axis=0)) @ np.array([2., 1.])
    changes[-1] += 2*abs(w[-1])+abs(h[-1])
    trade = changes*cost[0]/10000
    short = w+np.maximum(-h, 0)
    borrow = short*cost[1]/10000/12
    financing = np.maximum(h, 0)*cost[2]/10000/12
    contribution = np.column_stack([w*spread, h*market])
    gross = contribution.sum(axis=1)
    return gross, gross-trade-borrow-financing, contribution, changes, trade, borrow, financing


def hedge_summary(spread, market, weights):
    gross, net, components, changes, trade, borrow, financing = hedge_paths(spread, market, weights, HEDGE_COSTS['base'])
    return {'status': 'retained_exploratory_market_hedge', 'gross': excess_metrics(gross), 'cost_proxy_adjusted': excess_metrics(net),
        'cost_scenarios': {name: excess_metrics(hedge_paths(spread, market, weights, cost)[1]) for name, cost in HEDGE_COSTS.items()},
        'mean_momentum_multiplier': float(weights[:, 0].mean()), 'mean_market_multiplier': float(weights[:, 1].mean()),
        'maximum_equity_gross_target': float(np.max(2*weights[:, 0]+abs(weights[:, 1]))),
        'annualized_momentum_contribution': float(12*components[:, 0].mean()), 'annualized_market_contribution': float(12*components[:, 1].mean()),
        'annualized_trade_proxy': float(12*trade.mean()), 'annualized_short_borrow_proxy': float(12*borrow.mean()),
        'annualized_market_financing_proxy': float(12*financing.mean()),
        'monthly': {'weights': weights.tolist(), 'gross': gross.tolist(), 'cost_proxy_adjusted': net.tolist(), 'gross_target_change': changes.tolist()}}


def run_size_hedge(frame, *, repeats=999):
    if isinstance(repeats, bool) or not isinstance(repeats, int) or not 99 <= repeats <= 4999:
        raise ValueError('Use 99..4999 bootstrap repetitions.')
    spreads, market, weights, masks, leg_beta, frozen_legs = hedge_inputs(frame)
    summaries = {}
    for phase in ('bridge', 'evaluation'):
        mask = masks[phase]
        books = {name: hedge_summary(spreads[name.split('.')[0]][mask], market[mask], w[mask]) for name, w in weights.items()}
        regressions = descriptive_regression(frame.loc[mask], {name: b['monthly']['gross'] for name, b in books.items()}, ('Mkt-RF', 'SMB'))
        for name, book in books.items():
            book['market_size_regression_gross'] = regressions[name]
            if phase == 'bridge':
                book.pop('monthly')
        summaries[phase] = {'first': str(frame.index[mask][0]), 'last': str(frame.index[mask][-1]), 'months': int(mask.sum()), 'books': books}
    books = summaries['evaluation'].pop('books')
    pairs = hedge_pairs()
    left = np.column_stack([books[a]['monthly']['cost_proxy_adjusted'] for a, _ in pairs])
    right = np.column_stack([books[b]['monthly']['cost_proxy_adjusted'] for _, b in pairs])
    sensitivity = {}
    for block in (1, 3, 6):
        result = paired_sharpe_intervals(left, right, repeats=repeats, block_length=block)
        sensitivity[str(block)] = {k: v for k, v in result.items() if k != 'bands'}
        sensitivity[str(block)]['comparisons'] = [{'left': a, 'right': b, 'paired_sharpe_difference': band} for (a, b), band in zip(pairs, result['bands'])]
    comparisons = sensitivity['3']['comparisons']
    for c in comparisons:
        if c['right'].endswith('.unhedged'):
            books[c['left']]['paired_sharpe_difference_vs_unhedged'] = c['paired_sharpe_difference']
    return {'kind': 'size_momentum_hedge_study', 'data_kind': 'published_portfolio_spreads', 'candidate_count': 9,
        'candidate_definitions': hedge_specs(), 'study_protocol': hedge_protocol(), 'bootstrap_repeats': repeats,
        'primary_comparison': ['balanced.rolling60_lag2', 'balanced.frozen'], 'books': books, 'phases': summaries,
        'evaluation_first': summaries['evaluation']['first'], 'evaluation_last': summaries['evaluation']['last'],
        'evaluation_months': [str(m) for m in frame.index[masks['evaluation']]],
        'leg_market_betas': {'frozen': {g: frozen_legs[g].tolist() for g in GROUPS},
            'evaluation_rolling': {g: leg_beta[g][masks['evaluation']].tolist() for g in GROUPS}, 'columns': ['winner_excess', 'loser_excess']},
        'comparisons': comparisons, 'block_sensitivity': sensitivity,
        'positive_joint_sharpe_comparisons': [c['left']+' vs '+c['right'] for c in comparisons if c['paired_sharpe_difference']['simultaneous_low_95'] > 0],
        'flags': ['REUSED_SIZE_MOMENTUM_INPUTS: exact previously observed monthly input version',
            'CAUSAL_HEDGE_NOT_REALIZED_BETA_NEUTRALITY: lagged aggregate estimates cannot ensure future or stock-level neutrality',
            'UNKNOWN_CONSTITUENT_IMPLEMENTATION_COSTS: allocation, borrow and financing charges are scenario proxies'],
        'limitations': ['Original Momentum Crashes research warns that forward-looking betas inflate hedged results. This experiment uses only past monthly data and is not its daily-data replication.',
            'Frozen hedges control for a static change in market exposure; the primary question is whether rolling estimates add value beyond that control.',
            'Market factor exposure can improve a spread without creating new stock alpha. All nine books and all fixed cost/block scenarios remain in the record.',
            'Gross target 2 is the sum of separate equity legs before constituent overlap. No funded NAV, daily drawdown, trade capacity or real borrow access is established.',
            'Offline reuse requires the exact neighboring source report; copying only this report cannot reproduce its inputs. No raw market history is persisted.']}
