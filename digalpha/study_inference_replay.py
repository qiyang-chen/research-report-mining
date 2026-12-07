"""Independent scalar verification of saved real-study inference sensitivity."""

import numpy as np

from .book_replay import same
from .bootstrap_reference import paired_sharpe_intervals as old_intervals
from .hedge_controls_replay import verify_hedge_controls
from .report_refs import resolve_report_reference
from .studentized_reference import scalar_estimate_se, scalar_studentized_intervals
from .study_inference import audit_protocol


def _correlations(values):
    return {str(k): float(np.corrcoef(values[k:], values[:-k])[0, 1]) if np.std(values[k:]) > 0 and np.std(values[:-k]) > 0 else None for k in (1, 3, 6, 12)}


def _scalar_diagnostics(values, names, pairs):
    books, scores = {}, []
    n = len(values)
    for j, name in enumerate(names):
        x = values[:, j]; mu = float(x.mean()); sd = float(x.std(ddof=1)); deviation = x-mu
        gamma = [float(deviation[k:]@deviation[:n-k])/(n-1) for k in range(12)]
        annual_variance = 12*gamma[0]+2*sum((12-k)*gamma[k] for k in range(1, 12))
        books[name] = {'monthly_mean': mu, 'monthly_sample_std': sd, 'scaled_monthly_sharpe_ddof1': np.sqrt(12)*mu/sd,
            'arithmetic_12month_sum_variance': annual_variance, 'arithmetic_12month_sum_sharpe': 12*mu/np.sqrt(annual_variance),
            'aggregate_variance_to_iid_ratio': annual_variance/(12*sd*sd), 'pearson_acf': _correlations(x)}
        sigma = sd*np.sqrt((n-1)/n)
        score = np.sqrt(12*(n-1)/n)*(deviation/sigma-mu*(deviation**2-sigma**2)/(2*sigma**3))
        scores.append(score-score.mean())
    contrasts = []
    for a, b in pairs:
        estimates = {lag: scalar_estimate_se(values[:, a:a+1], values[:, b:b+1], lag) for lag in (0, 6, 12)}
        e0, e6, e12 = [float(estimates[lag][1][0]) for lag in (0, 6, 12)]
        contrasts.append({'difference': float(estimates[0][0][0]), 'score_pearson_acf': _correlations(scores[a]-scores[b]),
            'iid_influence_standard_error': e0, 'hac6_standard_error': e6, 'hac12_standard_error': e12,
            'hac6_to_iid_se_ratio': e6/e0, 'hac12_to_iid_se_ratio': e12/e0})
    return books, contrasts


def verify_study_inference(record, directory):
    protocol_record = resolve_report_reference(record['protocol_reference'], directory, 'study_inference_sensitivity_protocol', 128*1024)
    source = resolve_report_reference(record['source_reference'], directory, 'hedge_static_control_study')
    calibration = resolve_report_reference(record['calibration_reference'], directory, 'sharpe_inference_comparison')
    p = audit_protocol(source, calibration)
    for key in ('source_reference', 'calibration_reference'):
        same(record[key], protocol_record[key], 'audit protocol '+key)
    same(p, protocol_record['protocol'], 'saved pre-computation audit protocol')
    same(p, record['protocol'], 'audit result protocol')
    verified = verify_hedge_controls(source, directory)
    same(verified['status'], record['source_verification_status'], 'source verification status')
    for key in ('evaluation_first', 'evaluation_last', 'data_kind'):
        same(source[key], record[key], 'source '+key)
    same(source['run_id'], record['source_run_id'], 'source run identity')
    for key in ('is_new_market_validation', 'is_tradable_candidate_family'):
        same(False, record[key], 'audit interpretation '+key)
    names = p['book_order']; pairs = [(names.index(a), names.index(b)) for a, b in p['contrasts']]
    values = np.column_stack([source['books'][name]['monthly']['cost_proxy_adjusted'] for name in names])
    same(len(values), record['evaluation_months'], 'evaluation length')
    books, diagnostics = _scalar_diagnostics(values, names, pairs)
    same(books, record['book_diagnostics'], 'scalar time aggregation and autocorrelation')
    same(diagnostics, record['contrast_diagnostics'], 'scalar paired score/HAC diagnostics')
    left, right = values[:, [a for a, _ in pairs]], values[:, [b for _, b in pairs]]
    primary = p['contrasts'].index(p['primary_comparison'])
    restored, summaries = {}, {}
    for name, spec in p['methods'].items():
        kwargs = {'repeats': p['bootstrap_repeats'], 'block_length': spec['block_length'], 'seed': p['bootstrap_seed']}
        method = old_intervals
        if spec['type'] == 'studentized':
            method = scalar_studentized_intervals; kwargs['hac_lags'] = spec['hac_lags']
        output = method(left, right, **kwargs); restored[name] = output
        widths = [band['simultaneous_high_95']-band['simultaneous_low_95'] for band in output['bands']]
        mean = sum(widths)/len(widths)
        summaries[name] = {'primary_interval': output['bands'][primary], 'primary_joint_width': widths[primary],
            'mean_joint_width': mean, 'minimum_joint_width': min(widths), 'maximum_joint_width': max(widths),
            'primary_to_mean_width_ratio': widths[primary]/mean,
            'positive_joint_indices': [i for i, band in enumerate(output['bands']) if band['simultaneous_low_95'] > 0],
            'negative_joint_indices': [i for i, band in enumerate(output['bands']) if band['simultaneous_high_95'] < 0]}
    same(restored, record['inference'], 'all independent scalar inference outputs')
    same(summaries, record['method_summary'], 'per-method width/sign summaries')
    same([c['paired_sharpe_difference'] for c in source['comparisons']], restored['legacy_b3']['bands'], 'original source intervals')
    return {'kind': 'offline_study_inference_replay', 'source_run_id': record.get('run_id'),
        'status': 'independent_scalar_all_methods_dependence_and_aggregation_passed',
        'metric_groups_verified': len(names)+len(pairs)+len(p['methods']), 'paired_intervals_verified': len(pairs)*len(p['methods']),
        'source_monthly_book_rows_checked': len(values)*len(names), 'original_intervals_reproduced': len(pairs),
        'source_reference': record['source_reference'], 'calibration_reference': record['calibration_reference'],
        'network_calls': 0, 'is_new_market_validation': False,
        'limitations': ['Replays the source study and independently recomputes every audit interval with scalar reference algorithms, not only the primary comparison.',
            'Time aggregation and paired-score diagnostics use direct lag products. This numerical consistency does not establish actual market coverage or a tradable improvement.',
            'The simulation calibration is bounded hash-checked protocol context, not a recalibration or repeated simulation run.']}
