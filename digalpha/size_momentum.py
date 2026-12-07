"""Fixed size-conditioned momentum diagnostics from U.S. published monthly portfolios."""

import numpy as np
import pandas as pd

from .factor_mixture import descriptive_regression, mixture_input_trace as pack_size_inputs
from .size_momentum_data import INPUT_COLUMNS
from .statistics import paired_sharpe_intervals
from .volatility import excess_metrics

DRAGS = {'gross': 0, 'base': 100, 'stress': 300}  # Hypothetical annual total cost, in basis points.
BOOKS = {f'{w}_{size}': (w, share) for w in ('vw', 'ew') for size, share in [('balanced', 0.5), ('small', 1.0), ('big', 0.0)]}
ROUNDING_UNIT = 0.0001  # Conservative full 0.01 percentage point in each input, not half-unit rounding.


def size_specs():
    return {name: {'weighting': w, 'small_share': share, 'big_share': 1-share,
        'source_ids': ['aqr_momentum_fact_fiction', 'french_size_momentum'], 'catalog_id': 'size_conditioned_momentum',
        'parent': None if name == 'vw_balanced' else 'vw_balanced',
        'formula': 'share*(small_high-small_low)+(1-share)*(big_high-big_low); monthly prior (2-12) sorts, NYSE 30/70 momentum and median-size breakpoints.',
        'fidelity': 'Published U.S. portfolio decomposition with fixed size shares; no stock-level signals, microcap exclusion, live execution or learned allocation.'}
        for name, (w, share) in BOOKS.items()}


def size_pairs():
    return [(name, 'vw_balanced') for name in BOOKS if name != 'vw_balanced'] + [('vw_big', 'vw_small'), ('ew_big', 'ew_small')]


def size_protocol():
    return {'selection': 'None; six size/weighting books and seven contrasts fixed before evaluation.',
        'primary_comparison': ['vw_big', 'vw_balanced'], 'paired_contrasts': [list(p) for p in size_pairs()],
        'historical': '1964-01 through 2013-12; descriptive comparison with the publication era, not calibration.',
        'bridge': '2014-01 through 2016-12 descriptive only; overlaps publication and later market history.',
        'evaluation': '2017-01 onward, revised and already observed U.S. market history; not a fresh holdout.',
        'timing': 'Official monthly portfolio returns already use end t-1 formation and prior (2-12) information. Fixed size shares need no outcome fit or extra return shift.',
        'primary_inference': 'Seven paired Sharpe contrasts at annual 100 bps total cost drag, joint circular-block bands at 3 months and fixed 1/6-month sensitivity.',
        'cost_drag_bps_annual': DRAGS,
        'cost_definition': 'Subtract drag/10000/12 every month. This is a hypothetical all-in annual drag, not measured turnover, actual borrow, or the prior overlay entry/exit cost model.',
        'accounting': 'Zero-investment +1/-1 return spreads, gross exposure 2. RF cancels between legs and is not subtracted again. No funded NAV or CAGR.',
        'diagnostics': 'Winner excess return and negative loser excess return sum to the spread. Descriptive market/SMB regressions and small/big correlations are not stock-level neutrality or alpha tests.',
        'source_identity_audit': 'Reconstructed VW balanced minus published Mom must lie within 3 full 0.01 percentage-point units, a conservative publication-precision bound. No source repair.',
        'limitations': 'Equal weighting may increase exposure to smaller members within each size group; group membership, stock turnover and real cost differences are unavailable.'}


def size_masks(frame):
    index = frame.index
    if (tuple(frame.columns) != INPUT_COLUMNS or not isinstance(index, pd.PeriodIndex) or index.freqstr != 'M'
            or not 660 <= len(index) <= 2400 or not index.equals(pd.period_range('1964-01', index[-1], freq='M'))
            or not np.isfinite(frame.to_numpy()).all() or (frame.iloc[:, :8] <= -1).any().any()):
        raise ValueError('Require complete, finite size/momentum monthly inputs from 1964-01 with valid long-only leg returns.')
    masks = {'historical': index < pd.Period('2014-01', 'M'),
             'bridge': (index >= pd.Period('2014-01', 'M')) & (index < pd.Period('2017-01', 'M')),
             'evaluation': index >= pd.Period('2017-01', 'M')}
    if masks['historical'].sum() != 600 or masks['bridge'].sum() != 36 or masks['evaluation'].sum() < 24:
        raise ValueError('Incomplete fixed historical, bridge or evaluation period.')
    return masks


def size_paths(frame):
    paths = {}
    rf = frame['RF'].to_numpy()
    for name, (w, share) in BOOKS.items():
        winner = share*frame[w+'_small_high'].to_numpy() + (1-share)*frame[w+'_big_high'].to_numpy()
        loser = share*frame[w+'_small_low'].to_numpy() + (1-share)*frame[w+'_big_low'].to_numpy()
        paths[name] = {'gross': winner-loser, 'winner_excess': winner-rf, 'negative_loser_excess': rf-loser}
    return paths


def summarize_size_phase(frame, paths, mask, *, include_monthly):
    books = {}
    regressions = descriptive_regression(frame.loc[mask], {name: p['gross'][mask] for name, p in paths.items()}, ('Mkt-RF', 'SMB'))
    for name, p in paths.items():
        gross = p['gross'][mask]
        scenarios = {key: excess_metrics(gross-bps/10000/12) for key, bps in DRAGS.items()}
        book = {'status': 'retained_exploratory_size_diagnostic', 'gross': scenarios['gross'], 'cost_proxy_adjusted': scenarios['base'],
            'cost_scenarios': scenarios,
            'annualized_winner_excess_contribution': float(12*np.mean(p['winner_excess'][mask])),
            'annualized_negative_loser_excess_contribution': float(12*np.mean(p['negative_loser_excess'][mask])),
            'break_even_annual_total_drag_bps': float(12*np.mean(gross)*10000),
            'market_size_regression_gross': regressions[name]}
        if include_monthly:
            book['monthly'] = {key: value[mask].tolist() for key, value in p.items()}
            book['monthly']['cost_proxy_adjusted'] = (gross-DRAGS['base']/10000/12).tolist()
        books[name] = book
    return books


def run_size_momentum(frame, *, repeats=999):
    if isinstance(repeats, bool) or not isinstance(repeats, int) or not 99 <= repeats <= 4999:
        raise ValueError('Use 99..4999 bootstrap repetitions.')
    masks = size_masks(frame)
    paths = size_paths(frame)
    difference = paths['vw_balanced']['gross']-frame['Mom'].to_numpy()
    maximum = float(np.max(abs(difference)))
    if maximum > 3*ROUNDING_UNIT + 1e-14:
        raise ValueError('Reconstructed Mom differs beyond conservative source precision; refuse mixed definitions or vintages.')
    phases = {phase: {'first': str(frame.index[mask][0]), 'last': str(frame.index[mask][-1]), 'months': int(mask.sum()),
        'books': summarize_size_phase(frame, paths, mask, include_monthly=phase == 'evaluation'),
        'small_big_correlation': {w: float(np.corrcoef(paths[w+'_small']['gross'][mask], paths[w+'_big']['gross'][mask])[0, 1]) for w in ('vw', 'ew')}}
        for phase, mask in masks.items()}
    books = phases['evaluation'].pop('books')
    pairs = size_pairs()
    left = np.column_stack([books[a]['monthly']['cost_proxy_adjusted'] for a, _ in pairs])
    right = np.column_stack([books[b]['monthly']['cost_proxy_adjusted'] for _, b in pairs])
    sensitivity = {}
    for block in (1, 3, 6):
        result = paired_sharpe_intervals(left, right, repeats=repeats, block_length=block)
        sensitivity[str(block)] = {k: v for k, v in result.items() if k != 'bands'}
        sensitivity[str(block)]['comparisons'] = [{'left': a, 'right': b, 'paired_sharpe_difference': band} for (a, b), band in zip(pairs, result['bands'])]
    comparisons = sensitivity['3']['comparisons']
    for c in comparisons:
        if c['right'] == 'vw_balanced':
            books[c['left']]['paired_sharpe_difference_vs_balanced'] = c['paired_sharpe_difference']
    trace, digest = pack_size_inputs(frame)
    return {'kind': 'size_momentum_study', 'data_kind': 'published_portfolio_spreads', 'candidate_definitions': size_specs(),
        'candidate_count': len(books), 'study_protocol': size_protocol(), 'bootstrap_repeats': repeats,
        'reference': 'vw_balanced', 'primary_comparison': ['vw_big', 'vw_balanced'], 'books': books, 'phases': phases,
        'evaluation_first': str(frame.index[masks['evaluation']][0]), 'evaluation_last': str(frame.index[-1]),
        'evaluation_months': [str(m) for m in frame.index[masks['evaluation']]], 'input_trace': trace, 'derived_input_sha256': digest,
        'published_mom_audit': {'months': len(frame), 'maximum_absolute_difference': maximum,
            'conservative_absolute_bound': 3*ROUNDING_UNIT, 'mean_difference': float(difference.mean()), 'status': 'within_conservative_publication_precision_bound'},
        'comparisons': comparisons, 'block_sensitivity': sensitivity,
        'positive_joint_sharpe_comparisons': [c['left']+' vs '+c['right'] for c in comparisons if c['paired_sharpe_difference']['simultaneous_low_95'] > 0],
        'flags': ['REUSED_PUBLISHED_PORTFOLIO_HISTORY: revised U.S. group returns, not new independent stock data',
            'SIZE_GROUP_NOT_MICROCAP_FILTER: NYSE median breakpoint cannot certify microcap exclusion or liquidity',
            'HYPOTHETICAL_TOTAL_COST_DRAG: no observed turnover, short availability or cost difference between groups'],
        'limitations': ['The 2014 paper and its historical data release are not exactly replicated. Post-2016 dates are already observed locally.',
            'Published six-way sorts define broad size conditions; this is not stock IC, sector neutralization or a new individual-stock factor.',
            'A higher Sharpe in one size group does not establish a deployable improvement; joint uncertainty, return attribution and all weak alternatives remain visible.',
            'Break-even annual drag is the arithmetic mean spread in bps, can be negative, and is not a capacity or transaction-cost estimate.',
            'Descriptive regression intercepts have no significance test here and are not evidence of alpha. Funding, compounding and daily drawdowns are not reconstructed.']}
