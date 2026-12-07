"""Causal static controls for the market-allocation explanation of momentum hedges."""

import numpy as np

from .factor_mixture import descriptive_regression
from .size_hedge import GROUPS, HEDGE_COSTS, hedge_inputs, hedge_summary
from .statistics import paired_sharpe_intervals

CONTROL_METHODS = ('unhedged', 'launch_frozen', 'development_frozen', 'rolling60_lag2')
CONTROL_BLOCKS = (1, 3, 6, 12, 24)
CONTROL_SEEDS = (109, 23017)


def control_specs():
    return {g+'.'+m: {'size_group': g, 'method': m, 'source_ids': ['us_momentum_crashes', 'french_size_momentum'],
        'catalog_id': 'causal_hedge_static_controls', 'parent': None if m == 'unhedged' else g+'.unhedged',
        'formula': 'Gross-normalized momentum/market weights. Rolling uses trailing 60 months ending t-2. Launch control freezes the first 2017-01 rolling target. Development control averages causal targets dated 1990-01..2016-12, then normalizes 2*w+abs(h) to 2.',
        'fidelity': 'Controls conceived after earlier historical results. Frozen weights use only pre-evaluation observations, but this is still an exploratory follow-up on reused market history.'}
        for g in GROUPS for m in CONTROL_METHODS}


def control_pairs():
    return [(g+'.'+m, g+'.unhedged') for g in GROUPS for m in CONTROL_METHODS[1:]] + [
        (g+'.rolling60_lag2', g+'.'+m) for g in GROUPS for m in ('launch_frozen', 'development_frozen')]


def control_protocol():
    return {'selection': 'None; twelve books and fifteen paired comparisons fixed before this follow-up run.',
        'research_timing': 'FOLLOW_UP_AFTER_PRIOR_RESULTS: controls address the prior hindsight exposure audit; they do not restore a fresh holdout.',
        'primary_comparison': ['balanced.rolling60_lag2', 'balanced.launch_frozen'],
        'paired_contrasts': [list(p) for p in control_pairs()],
        'evaluation': '2017-01 onward, same saved revised U.S. size-momentum history.',
        'launch_control': 'Freeze the 2017-01 rolling target, estimated from 2011-12 through 2016-11. No post-launch return determines this static target.',
        'development_control': 'Mean of causal rolling targets dated 1990-01 through 2016-12. Rescale their net mean target by 2/(2*mean(w)+abs(mean(h))). No evaluation observations or return optimization.',
        'rolling_control': 'Same 60-month lag2 estimator and gross target 2 as the original hedge study; no window tuning.',
        'historical_accounting': 'Static controls do not have a pretend 1990-2016 backtest. Their target estimates are formed before evaluation and are held only from 2017-01.',
        'primary_inference': 'Base-cost Sharpe differences, joint family of fifteen, 3-month circular blocks with seed 109.',
        'robustness': {'blocks': list(CONTROL_BLOCKS), 'seeds': list(CONTROL_SEEDS), 'default_repetitions': 4999,
            'meaning': 'All ten settings reported, no best-setting selection. 12/24-month blocks in a short evaluation span have few effective independent chunks.'},
        'costs': {name: {'trade_bps': c[0], 'annual_short_borrow_bps': c[1], 'annual_long_market_financing_spread_bps': c[2]} for name, c in HEDGE_COSTS.items()},
        'cost_accounting': 'Same gross-target change, entry/exit, short borrow and extra market financing proxies as the original hedge study; no constituent trades or additional RF subtraction.',
        'library_interpretation': 'Rolling books are evaluated against their launch-frozen control; static books against unhedged. A positive result versus unhedged alone does not validate dynamic updating.',
        'scope': 'Path-based bootstrap holds constructed weights/returns fixed rather than refitting the strategy in each resample. No correction over all past project experiments, no authenticated point-in-time data or actual trading cost estimate.'}


def prepare_control_weights(frame):
    spreads, market, old_weights, _, _, _ = hedge_inputs(frame)
    count = len(frame)-636
    weights, parameters = {}, {}
    for g in GROUPS:
        rolling = old_weights[g+'.rolling60_lag2']
        launch = rolling[636].copy()
        average = rolling[312:636].mean(axis=0)
        gross = 2*average[0]+abs(average[1])
        if not np.isfinite(gross) or gross <= 0:
            raise ValueError('Invalid development mean target.')
        development = average*(2/gross)
        parameters[g] = {'launch_target': launch.tolist(), 'development_mean_target_before_normalization': average.tolist(),
            'development_mean_gross_before_normalization': float(gross), 'development_frozen_target': development.tolist()}
        for method in CONTROL_METHODS:
            target = [1., 0.] if method == 'unhedged' else launch if method == 'launch_frozen' else development
            w = rolling[636:].copy() if method == 'rolling60_lag2' else np.tile(target, (count, 1))
            if not np.isfinite(w).all() or (w[:, 0] < 0).any() or not np.allclose(2*w[:, 0]+abs(w[:, 1]), 2, rtol=0, atol=1e-13):
                raise ValueError('Invalid control target or gross normalization.')
            weights[g+'.'+method] = w
    return {g: spreads[g][636:] for g in GROUPS}, market[636:], weights, parameters


def run_hedge_controls(frame, *, repeats=4999):
    if isinstance(repeats, bool) or not isinstance(repeats, int) or not 99 <= repeats <= 4999:
        raise ValueError('Use 99..4999 bootstrap repetitions.')
    spreads, market, weights, parameters = prepare_control_weights(frame)
    books = {name: hedge_summary(spreads[name.split('.')[0]], market, w) for name, w in weights.items()}
    regressions = descriptive_regression(frame.iloc[636:], {name: b['monthly']['gross'] for name, b in books.items()}, ('Mkt-RF', 'SMB'))
    for name, book in books.items():
        book['market_size_regression_gross'] = regressions[name]
    pairs = control_pairs()
    left, right = np.column_stack([books[a]['monthly']['cost_proxy_adjusted'] for a, _ in pairs]), np.column_stack([books[b]['monthly']['cost_proxy_adjusted'] for _, b in pairs])
    sensitivity = {}
    for block in CONTROL_BLOCKS:
        for seed in CONTROL_SEEDS:
            result = paired_sharpe_intervals(left, right, repeats=repeats, block_length=block, seed=seed)
            entry = {k: v for k, v in result.items() if k != 'bands'}
            entry['comparisons'] = [{'left': a, 'right': b, 'paired_sharpe_difference': band} for (a, b), band in zip(pairs, result['bands'])]
            sensitivity[f'block{block}_seed{seed}'] = entry
    comparisons = sensitivity['block3_seed109']['comparisons']
    lookup = {(c['left'], c['right']): c['paired_sharpe_difference'] for c in comparisons}
    for name, book in books.items():
        g, method = name.split('.')
        reference = None if method == 'unhedged' else g+'.launch_frozen' if method == 'rolling60_lag2' else g+'.unhedged'
        book['comparison_reference'] = reference
        book['paired_sharpe_difference'] = lookup[(name, reference)] if reference else None
    return {'kind': 'hedge_static_control_study', 'data_kind': 'published_portfolio_spreads', 'candidate_count': 12,
        'candidate_definitions': control_specs(), 'study_protocol': control_protocol(), 'bootstrap_repeats': repeats,
        'primary_comparison': ['balanced.rolling60_lag2', 'balanced.launch_frozen'], 'books': books, 'frozen_parameters': parameters,
        'evaluation_first': str(frame.index[636]), 'evaluation_last': str(frame.index[-1]), 'evaluation_months': [str(m) for m in frame.index[636:]],
        'development_target_first': str(frame.index[312]), 'development_target_last': str(frame.index[635]),
        'launch_beta_window_first': str(frame.index[575]), 'launch_beta_window_last': str(frame.index[634]),
        'comparisons': comparisons, 'block_seed_sensitivity': sensitivity,
        'positive_joint_sharpe_comparisons': [c['left']+' vs '+c['right'] for c in comparisons if c['paired_sharpe_difference']['simultaneous_low_95'] > 0],
        'flags': ['FOLLOW_UP_AFTER_OBSERVED_RESULTS: new controls, same previously analyzed market history',
            'CAUSAL_STATIC_TARGETS: neither static control uses evaluation-period returns or mean weights',
            'DYNAMIC_INCREMENT_IS_SEPARATE_FROM_MARKET_ALLOCATION: rolling compared to launch-frozen, not just an old near-zero hedge',
            'NO_FRESH_HOLDOUT_OR_EXECUTION_COSTS: revised aggregate inputs and target-cost proxies'],
        'limitations': ['A control can be causal at its launch date while the research design is still informed by later observed results; these are different questions.',
            'All fifteen contrasts, two seeds and five block lengths remain visible. No best block length, seed, size group or static target is selected.',
            'The historical rolling/unhedged books repeat earlier paths and are not independent evidence. Library roles distinguish static allocation from incremental updating.',
            'Long blocks offer a sensitivity check, not a guarantee of reliable inference from 117 months or a correction for all prior factor searches.',
            'Same neighboring source report is required for replay. No raw data, daily trades, original stock membership or deployable trading capacity is reconstructed.']}
