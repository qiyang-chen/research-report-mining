"""Independent monthly OLS refits and scalar accounting for saved causal market hedges."""

import numpy as np

from .book_replay import same
from .crash_replay import _metrics
from .mixture_replay import _regression
from .size_hedge import hedge_specs, hedge_protocol, hedge_pairs
from .statistics import paired_sharpe_intervals
from .study_inputs import resolve_size_input_reference


def reference_hedge_inputs(frame):
    a = frame.to_numpy()
    market, rf = a[:, 9], a[:, 11]
    spreads, rolling, frozen, weights = {}, {}, {}, {}
    for group, offset in [('small', 0), ('big', 2)]:
        legs = np.column_stack([a[:, offset+1]-rf, a[:, offset]-rf])
        spreads[group] = legs[:, 0]-legs[:, 1]
        x = np.column_stack([np.ones(312), market[:312]])
        fit, _, rank, _ = np.linalg.lstsq(x, legs[:312], rcond=None)
        if rank != 2:
            raise ValueError('Degenerate frozen market regression.')
        frozen[group] = fit[1]
        rolling[group] = np.full((len(frame), 2), np.nan)
        for i in range(61, len(frame)):
            start, stop = i-61, i-1
            x = np.column_stack([np.ones(60), market[start:stop]])
            fit, _, rank, _ = np.linalg.lstsq(x, legs[start:stop], rcond=None)
            if rank != 2:
                raise ValueError('Degenerate trailing market regression.')
            rolling[group][i] = fit[1]
    spreads['balanced'] = (spreads['small']+spreads['big'])/2
    rolling['balanced'] = (rolling['small']+rolling['big'])/2
    frozen['balanced'] = (frozen['small']+frozen['big'])/2
    for g in ('balanced', 'small', 'big'):
        for method in ('unhedged', 'frozen', 'rolling60_lag2'):
            w = np.full((len(frame), 2), np.nan)
            for i in range(312, len(frame)):
                b = 0 if method == 'unhedged' else frozen[g][0]-frozen[g][1] if method == 'frozen' else rolling[g][i, 0]-rolling[g][i, 1]
                w[i, 0] = 2/(2+abs(b)); w[i, 1] = -b*w[i, 0]
            weights[g+'.'+method] = w
    return spreads, market, weights, rolling, frozen


def _path(spread, market, weights, cost):
    gross, components, changes, trade, borrow, financing = [], [], [], [], [], []
    old_w, old_h = 0., 0.
    for i, ((w, h), s, m) in enumerate(zip(weights, spread, market)):
        component = [w*s, h*m]
        change = 2*abs(w-old_w)+abs(h-old_h)
        if i == len(weights)-1:
            change += 2*abs(w)+abs(h)
        components.append(component); gross.append(sum(component)); changes.append(change)
        trade.append(change*cost[0]/10000)
        borrow.append((w+max(-h, 0))*cost[1]/10000/12)
        financing.append(max(h, 0)*cost[2]/10000/12)
        old_w, old_h = w, h
    gross, components, changes, trade, borrow, financing = map(np.asarray, (gross, components, changes, trade, borrow, financing))
    return gross, gross-trade-borrow-financing, components, changes, trade, borrow, financing


def _summary(spread, market, w):
    gross, net, components, change, trade, borrow, financing = _path(spread, market, w, (10, 100, 50))
    return {'status': 'retained_exploratory_market_hedge', 'gross': _metrics(gross), 'cost_proxy_adjusted': _metrics(net),
        'cost_scenarios': {n: _metrics(_path(spread, market, w, c)[1]) for n, c in [('frictionless', (0, 0, 0)), ('base', (10, 100, 50)), ('stress', (25, 300, 150))]},
        'mean_momentum_multiplier': float(w[:, 0].mean()), 'mean_market_multiplier': float(w[:, 1].mean()),
        'maximum_equity_gross_target': float(max(2*row[0]+abs(row[1]) for row in w)),
        'annualized_momentum_contribution': float(12*components[:, 0].mean()), 'annualized_market_contribution': float(12*components[:, 1].mean()),
        'annualized_trade_proxy': float(12*trade.mean()), 'annualized_short_borrow_proxy': float(12*borrow.mean()),
        'annualized_market_financing_proxy': float(12*financing.mean()),
        'monthly': {'weights': w.tolist(), 'gross': gross.tolist(), 'cost_proxy_adjusted': net.tolist(), 'gross_target_change': change.tolist()}}


def verify_size_hedge(record, directory):
    same('size_momentum_hedge_study', record['kind'], 'study kind')
    same(hedge_specs(), record['candidate_definitions'], 'fixed definitions')
    same(hedge_protocol(), record['study_protocol'], 'fixed protocol')
    frame, _, source_kind = resolve_size_input_reference(record['input_reference'], directory)
    same(record['input_reference']['derived_input_sha256'], record['derived_input_sha256'], 'input digest')
    if record.get('data_identity'):
        same(record['derived_input_sha256'], record['data_identity']['derived_input_sha256'], 'data identity digest')
    if source_kind == 'synthetic':
        same('synthetic', record['data_kind'], 'synthetic source label')
    spreads, market, weights, rolling, frozen = reference_hedge_inputs(frame)
    same(9, record['candidate_count'], 'family size')
    same(['balanced.rolling60_lag2', 'balanced.frozen'], record['primary_comparison'], 'primary comparison')
    same(set(weights), set(record['books']), 'books')
    same(set(weights), set(record['phases']['bridge']['books']), 'bridge books')
    same({'bridge', 'evaluation'}, set(record['phases']), 'phase family')
    same([str(m) for m in frame.index[636:]], record['evaluation_months'], 'evaluation months')
    same(str(frame.index[636]), record['evaluation_first'], 'evaluation start')
    same(str(frame.index[-1]), record['evaluation_last'], 'evaluation end')
    same({'frozen': {g: frozen[g].tolist() for g in ('balanced', 'small', 'big')},
          'evaluation_rolling': {g: rolling[g][636:].tolist() for g in ('balanced', 'small', 'big')},
          'columns': ['winner_excess', 'loser_excess']}, record['leg_market_betas'], 'leg market betas')
    outputs = {}
    for phase, sl in [('bridge', slice(312, 636)), ('evaluation', slice(636, len(frame)))]:
        phase_record = record['phases'][phase]
        same(str(frame.index[sl][0]), phase_record['first'], phase+'/first')
        same(str(frame.index[sl][-1]), phase_record['last'], phase+'/last')
        same(len(frame.index[sl]), phase_record['months'], phase+'/months')
        for name, w in weights.items():
            rebuilt = _summary(spreads[name.split('.')[0]][sl], market[sl], w[sl])
            rebuilt['market_size_regression_gross'] = _regression(frame.iloc[sl], np.asarray(rebuilt['monthly']['gross']), ('Mkt-RF', 'SMB'))
            if phase == 'bridge':
                rebuilt.pop('monthly')
                same(rebuilt, phase_record['books'][name], phase+'/'+name)
            else:
                outputs[name] = np.asarray(rebuilt['monthly']['cost_proxy_adjusted'])
                expected_band = not name.endswith('.unhedged')
                if ('paired_sharpe_difference_vs_unhedged' in record['books'][name]) != expected_band:
                    raise ValueError('Unexpected per-book comparison schema.')
                same(rebuilt, {k: v for k, v in record['books'][name].items() if k != 'paired_sharpe_difference_vs_unhedged'}, phase+'/'+name)
    repeats = record['bootstrap_repeats']
    if isinstance(repeats, bool) or not isinstance(repeats, int) or not 99 <= repeats <= 4999:
        raise ValueError('Invalid original inference count.')
    pairs = hedge_pairs()
    left, right = np.column_stack([outputs[a] for a, _ in pairs]), np.column_stack([outputs[b] for _, b in pairs])
    same({'1', '3', '6'}, set(record['block_sensitivity']), 'block family')
    counts = {}
    for block in (1, 3, 6):
        result = paired_sharpe_intervals(left, right, repeats=repeats, block_length=block)
        comparisons = [{'left': a, 'right': b, 'paired_sharpe_difference': band} for (a, b), band in zip(pairs, result['bands'])]
        restored = {k: v for k, v in result.items() if k != 'bands'}; restored['comparisons'] = comparisons
        same(restored, record['block_sensitivity'][str(block)], 'block '+str(block))
        positive = [c['left']+' vs '+c['right'] for c in comparisons if c['paired_sharpe_difference']['simultaneous_low_95'] > 0]
        counts[str(block)] = len(positive)
        if block == 3:
            same(comparisons, record['comparisons'], 'main comparisons')
            same(positive, record['positive_joint_sharpe_comparisons'], 'positive comparisons')
            for c in comparisons:
                if c['right'].endswith('.unhedged'):
                    same(c['paired_sharpe_difference'], record['books'][c['left']]['paired_sharpe_difference_vs_unhedged'], 'book band')
    return {'kind': 'offline_size_hedge_replay', 'source_run_id': record.get('run_id'),
        'status': 'independent_monthly_ols_hedge_and_accounting_consistency_passed',
        'input_reference': record['input_reference'], 'input_months': len(frame), 'evaluation_monthly_book_rows_checked': (len(frame)-636)*9,
        'metric_groups_verified': 90, 'paired_intervals_verified': 27, 'positive_joint_comparisons_by_block': counts,
        'network_calls': 0, 'is_new_market_validation': False,
        'limitations': ['Reads one exact SHA256-verified neighboring source report, then independently refits each monthly OLS with an intercept and reconstructs gross-normalized weights, costs, attribution and original intervals.',
            'The shared bootstrap definition checks consistency; source authenticity, individual-stock risk and real execution costs remain unverified. No new independent market evidence is created.']}
