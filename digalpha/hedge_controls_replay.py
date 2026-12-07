"""Independent refits, frozen targets and accounting for causal static controls."""

import numpy as np

from .book_replay import same
from .hedge_controls import control_specs, control_protocol, control_pairs
from .mixture_replay import _regression
from .size_hedge_replay import reference_hedge_inputs, _summary
from .statistics import paired_sharpe_intervals
from .study_inputs import resolve_size_input_reference


def verify_hedge_controls(record, directory):
    same('hedge_static_control_study', record['kind'], 'control study kind')
    same(control_specs(), record['candidate_definitions'], 'fixed control definitions')
    same(control_protocol(), record['study_protocol'], 'fixed control protocol')
    frame, _, source_kind = resolve_size_input_reference(record['input_reference'], directory)
    same(record['input_reference']['derived_input_sha256'], record['derived_input_sha256'], 'input digest')
    if record.get('data_identity'):
        same(record['derived_input_sha256'], record['data_identity']['derived_input_sha256'], 'data identity digest')
    if source_kind == 'synthetic':
        same('synthetic', record['data_kind'], 'synthetic source label')
    spreads, market, old_weights, _, _ = reference_hedge_inputs(frame)
    weights, parameters = {}, {}
    for g in ('balanced', 'small', 'big'):
        dynamic = old_weights[g+'.rolling60_lag2']
        launch = dynamic[636]
        mean_target = np.array([sum(float(row[j]) for row in dynamic[312:636])/324 for j in (0, 1)])
        before_gross = 2*mean_target[0]+abs(mean_target[1])
        development = mean_target*2/before_gross
        parameters[g] = {'launch_target': launch.tolist(), 'development_mean_target_before_normalization': mean_target.tolist(),
            'development_mean_gross_before_normalization': float(before_gross), 'development_frozen_target': development.tolist()}
        for method in ('unhedged', 'launch_frozen', 'development_frozen', 'rolling60_lag2'):
            target = [1., 0.] if method == 'unhedged' else launch if method == 'launch_frozen' else development
            weights[g+'.'+method] = dynamic[636:] if method == 'rolling60_lag2' else np.asarray([list(target) for _ in frame.index[636:]])
    same(parameters, record['frozen_parameters'], 'causal static target estimates')
    same(12, record['candidate_count'], 'family size')
    same(set(weights), set(record['books']), 'complete family')
    same(['balanced.rolling60_lag2', 'balanced.launch_frozen'], record['primary_comparison'], 'primary pair')
    same([str(m) for m in frame.index[636:]], record['evaluation_months'], 'evaluation calendar')
    for field, index in [('evaluation_first', 636), ('evaluation_last', -1), ('development_target_first', 312),
                         ('development_target_last', 635), ('launch_beta_window_first', 575), ('launch_beta_window_last', 634)]:
        same(str(frame.index[index]), record[field], field)
    outputs = {}
    for name, w in weights.items():
        rebuilt = _summary(spreads[name.split('.')[0]][636:], market[636:], w)
        rebuilt['market_size_regression_gross'] = _regression(frame.iloc[636:], np.asarray(rebuilt['monthly']['gross']), ('Mkt-RF', 'SMB'))
        same(rebuilt, {k: v for k, v in record['books'][name].items() if k not in {'comparison_reference', 'paired_sharpe_difference'}}, name)
        outputs[name] = np.asarray(rebuilt['monthly']['cost_proxy_adjusted'])
    repetitions = record['bootstrap_repeats']
    if isinstance(repetitions, bool) or not isinstance(repetitions, int) or not 99 <= repetitions <= 4999:
        raise ValueError('Invalid original control repetitions.')
    pairs = control_pairs()
    left, right = np.column_stack([outputs[a] for a, _ in pairs]), np.column_stack([outputs[b] for _, b in pairs])
    expected_settings = {f'block{block}_seed{seed}' for block in (1, 3, 6, 12, 24) for seed in (109, 23017)}
    same(expected_settings, set(record['block_seed_sensitivity']), 'complete seed/block sensitivity')
    replay_summary = {}
    for block in (1, 3, 6, 12, 24):
        for seed in (109, 23017):
            setting = f'block{block}_seed{seed}'
            result = paired_sharpe_intervals(left, right, repeats=repetitions, block_length=block, seed=seed)
            comparisons = [{'left': a, 'right': b, 'paired_sharpe_difference': band} for (a, b), band in zip(pairs, result['bands'])]
            restored = {k: v for k, v in result.items() if k != 'bands'}; restored['comparisons'] = comparisons
            same(restored, record['block_seed_sensitivity'][setting], setting)
            positive = [c['left']+' vs '+c['right'] for c in comparisons if c['paired_sharpe_difference']['simultaneous_low_95'] > 0]
            primary = next(c['paired_sharpe_difference'] for c in comparisons if [c['left'], c['right']] == record['primary_comparison'])
            replay_summary[setting] = {'joint_radius': result['joint_radius'], 'primary_sharpe_difference': primary, 'positive_joint_comparisons': positive}
            if block == 3 and seed == 109:
                same(comparisons, record['comparisons'], 'main comparison family')
                same(positive, record['positive_joint_sharpe_comparisons'], 'main positive comparisons')
                lookup = {(c['left'], c['right']): c['paired_sharpe_difference'] for c in comparisons}
                for name, book in record['books'].items():
                    group, method = name.split('.')
                    ref = None if method == 'unhedged' else group+'.launch_frozen' if method == 'rolling60_lag2' else group+'.unhedged'
                    same(ref, book['comparison_reference'], 'per-book comparison role')
                    same(lookup[(name, ref)] if ref else None, book['paired_sharpe_difference'], 'per-book role interval')
    return {'kind': 'offline_hedge_controls_replay', 'source_run_id': record.get('run_id'),
        'status': 'independent_causal_static_targets_and_accounting_consistency_passed', 'input_reference': record['input_reference'],
        'input_months': len(frame), 'evaluation_monthly_book_rows_checked': (len(frame)-636)*12, 'metric_groups_verified': 60,
        'paired_intervals_verified': 150, 'block_sensitivity': replay_summary, 'original_bootstrap_repeats': repetitions,
        'network_calls': 0, 'is_new_market_validation': False,
        'limitations': ['Refits rolling OLS and reconstructs both pre-evaluation static controls and all twelve books using scalar accounting.',
            'Checks all original fifteen-family intervals over ten block/seed settings. The bootstrap definition is shared; separate frozen-reference tests verify its optimized implementation.',
            'This is consistency of reused historical inputs, not a new untouched sample, real execution result or a correction across project-wide research iterations.']}
