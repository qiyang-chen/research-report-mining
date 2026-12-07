"""Scalar reconstruction of size-conditioned monthly spreads and their stored diagnostics."""

import hashlib
import json

import numpy as np
import pandas as pd

from .book_replay import same
from .crash_replay import _metrics
from .mixture_replay import _regression
from .size_momentum import size_specs, size_protocol, size_pairs
from .size_momentum_data import INPUT_COLUMNS
from .statistics import paired_sharpe_intervals


def verify_size_momentum(record):
    if record.get('kind') != 'size_momentum_study':
        raise ValueError('Expected a size-conditioned momentum study.')
    same(size_specs(), record['candidate_definitions'], 'fixed size definitions')
    same(size_protocol(), record['study_protocol'], 'fixed size protocol')
    trace = record['input_trace']
    if set(trace) != {'months', 'columns', 'values'} or trace['columns'] != list(INPUT_COLUMNS):
        raise ValueError('Invalid size/momentum saved input schema.')
    index = pd.PeriodIndex(trace['months'], freq='M')
    values = np.asarray(trace['values'], float)
    if (not 660 <= len(index) <= 2400 or not index.equals(pd.period_range('1964-01', index[-1], freq='M'))
            or values.shape != (len(index), 12) or not np.isfinite(values).all() or (values[:, :8] <= -1).any()):
        raise ValueError('Invalid size/momentum input calendar or values.')
    digest = hashlib.sha256(json.dumps(trace, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    same(digest, record['derived_input_sha256'], 'input digest')
    if record.get('data_identity'):
        same(digest, record['data_identity']['derived_input_sha256'], 'source input digest')
    frame = pd.DataFrame(values, index=index, columns=INPUT_COLUMNS)
    paths = {}
    # Independent column selection and per-month arithmetic: do not call production paths/summary.
    for weighting, offset in [('vw', 0), ('ew', 4)]:
        for size, share in [('balanced', 0.5), ('small', 1.), ('big', 0.)]:
            entries = []
            for row in values:
                win = share*row[offset+1] + (1-share)*row[offset+3]
                lose = share*row[offset] + (1-share)*row[offset+2]
                entries.append((win-lose, win-row[11], row[11]-lose))
            paths[weighting+'_'+size] = np.asarray(entries)
    names = list(paths)
    same(set(names), set(record['books']), 'complete book family')
    same(6, record['candidate_count'], 'book count')
    same('vw_balanced', record['reference'], 'reference')
    same(['vw_big', 'vw_balanced'], record['primary_comparison'], 'primary contrast')
    difference = paths['vw_balanced'][:, 0]-values[:, 8]
    if np.max(abs(difference)) > 0.0003+1e-14:
        raise ValueError('Published Mom identity exceeds its precision bound.')
    audit = {'months': len(index), 'maximum_absolute_difference': float(np.max(abs(difference))),
        'conservative_absolute_bound': 3*0.0001, 'mean_difference': float(np.mean(difference)),
        'status': 'within_conservative_publication_precision_bound'}
    same(audit, record['published_mom_audit'], 'source Mom identity audit')
    phase_masks = {'historical': np.arange(len(index)) < 600,
                   'bridge': (np.arange(len(index)) >= 600) & (np.arange(len(index)) < 636),
                   'evaluation': np.arange(len(index)) >= 636}
    same(set(phase_masks), set(record['phases']), 'complete phases')
    outputs = {}
    for phase, mask in phase_masks.items():
        phase_record = record['phases'][phase]
        same(str(index[mask][0]), phase_record['first'], phase+'/first')
        same(str(index[mask][-1]), phase_record['last'], phase+'/last')
        same(int(mask.sum()), phase_record['months'], phase+'/months')
        target_books = record['books'] if phase == 'evaluation' else phase_record['books']
        same(set(names), set(target_books), phase+'/family')
        for name, raw in paths.items():
            gross, win, short = raw[mask].T
            base = np.asarray([float(r)-0.01/12 for r in gross])
            scenarios = {key: _metrics(np.asarray([float(r)-bps/10000/12 for r in gross]))
                         for key, bps in [('gross', 0), ('base', 100), ('stress', 300)]}
            restored = {'status': 'retained_exploratory_size_diagnostic', 'gross': scenarios['gross'],
                'cost_proxy_adjusted': scenarios['base'], 'cost_scenarios': scenarios,
                'annualized_winner_excess_contribution': float(12*win.mean()),
                'annualized_negative_loser_excess_contribution': float(12*short.mean()),
                'break_even_annual_total_drag_bps': float(12*gross.mean()*10000),
                'market_size_regression_gross': _regression(frame.loc[mask], gross, ('Mkt-RF', 'SMB'))}
            if phase == 'evaluation':
                restored['monthly'] = {'gross': gross.tolist(), 'winner_excess': win.tolist(),
                    'negative_loser_excess': short.tolist(), 'cost_proxy_adjusted': base.tolist()}
                outputs[name] = base
            same(restored, {k: v for k, v in target_books[name].items() if k != 'paired_sharpe_difference_vs_balanced'}, phase+'/'+name)
        correlations = {w: float(np.corrcoef(paths[w+'_small'][mask, 0], paths[w+'_big'][mask, 0])[0, 1]) for w in ('vw', 'ew')}
        same(correlations, phase_record['small_big_correlation'], phase+'/correlation')
    evaluation = index[636:]
    same([str(m) for m in evaluation], record['evaluation_months'], 'evaluation months')
    same(str(evaluation[0]), record['evaluation_first'], 'evaluation first')
    same(str(evaluation[-1]), record['evaluation_last'], 'evaluation last')
    repeats = record['bootstrap_repeats']
    if isinstance(repeats, bool) or not isinstance(repeats, int) or not 99 <= repeats <= 4999:
        raise ValueError('Invalid original bootstrap repetitions.')
    pairs = size_pairs()
    same({'1', '3', '6'}, set(record['block_sensitivity']), 'block sensitivity family')
    left, right = np.column_stack([outputs[a] for a, _ in pairs]), np.column_stack([outputs[b] for _, b in pairs])
    counts = {}
    for block in (1, 3, 6):
        result = paired_sharpe_intervals(left, right, repeats=repeats, block_length=block)
        comparisons = [{'left': a, 'right': b, 'paired_sharpe_difference': band} for (a, b), band in zip(pairs, result['bands'])]
        restored = {k: v for k, v in result.items() if k != 'bands'}
        restored['comparisons'] = comparisons
        same(restored, record['block_sensitivity'][str(block)], 'block '+str(block))
        positive = [c['left']+' vs '+c['right'] for c in comparisons if c['paired_sharpe_difference']['simultaneous_low_95'] > 0]
        counts[str(block)] = len(positive)
        if block == 3:
            same(comparisons, record['comparisons'], 'main comparison family')
            same(positive, record['positive_joint_sharpe_comparisons'], 'positive comparisons')
            for c in comparisons:
                if c['right'] == 'vw_balanced':
                    same(c['paired_sharpe_difference'], record['books'][c['left']]['paired_sharpe_difference_vs_balanced'], 'book interval')
    return {'kind': 'offline_size_momentum_replay', 'source_run_id': record.get('run_id'),
        'status': 'scalar_spreads_cost_drag_and_diagnostics_consistency_passed', 'input_months': len(index),
        'evaluation_monthly_book_rows_checked': len(evaluation)*6, 'metric_groups_verified': 18*5,
        'paired_intervals_verified': 21, 'positive_joint_comparisons_by_block': counts,
        'network_calls': 0, 'is_new_market_validation': False,
        'limitations': ['Reconstructs all six spread paths, three phases, cost scenarios, return contributions, descriptive OLS and original joint bands from saved monthly aggregate inputs.',
            'Does not authenticate source releases or reconstruct individual-stock portfolios, real turnover or execution costs. Consistency is not independent market evidence.']}
