"""Offline, post-result inference sensitivity for a fully replayed hedge-control study."""

from pathlib import Path

import numpy as np

from .book_replay import same
from .hedge_controls import control_pairs, control_specs
from .hedge_controls_replay import verify_hedge_controls
from .inference_comparison import comparison_protocol
from .report_refs import read_report_reference
from .studentized import _score, bartlett_variance
from .studentized_shared import book_inference_grid

LAGS = (1, 3, 6, 12)


def audit_protocol(source, calibration):
    p = calibration['protocol']
    same('synthetic', calibration['data_kind'], 'calibration context data kind')
    same(False, calibration['is_new_market_validation'], 'calibration context interpretation')
    same(.95, calibration['nominal_joint_coverage'], 'calibration context nominal coverage')
    same(comparison_protocol(p['trials'], p['bootstrap_repeats'], p['seed']), p, 'calibration context fixed protocol')
    return {'methods': p['methods'], 'primary_method': p['primary_method'], 'legacy_reference': 'legacy_b3',
        'bootstrap_repeats': source['bootstrap_repeats'], 'bootstrap_seed': 109,
        'book_order': list(control_specs()), 'contrasts': [list(pair) for pair in control_pairs()],
        'primary_comparison': source['primary_comparison'], 'descriptive_acf_lags': list(LAGS),
        'selection': 'None. Apply all five previously compared methods to the same fifteen source contrasts and unchanged base-cost return paths.',
        'timing': 'POST_RESULT_METHOD_SENSITIVITY: source market returns and simulation comparisons were already observed. No fresh holdout, factor candidate or new market evidence.',
        'time_aggregation': 'Descriptive 12-month arithmetic-sum Sharpe = 12*mean/sqrt(12*gamma0+2*sum((12-k)*gammak,k=1..11)); gamma uses full-sample-centered lag products divided by n-1. Not compounded annual return Sharpe or a new trading target.',
        'time_aggregation_source': {'title': 'Andrew W. Lo (MIT), The Statistics of Sharpe Ratios (2002)',
            'url': 'https://rpc.cfainstitute.org/research/financial-analysts-journal/2002/the-statistics-of-sharpe-ratios',
            'fidelity': 'Motivation for distinguishing monthly scaling from time aggregation; finite-sample lag-product normalization is an explicit project convention.'},
        'calibration_context': 'Bounded file identity and fixed protocol checked. Simulation outcome frequencies are linked context; this command does not rerun calibration or certify coverage on market returns.',
        'legacy_consistency': 'Use the source bootstrap repetitions and seed 109 so legacy_b3 must reproduce every original primary interval.',
        'source_validation': 'Independent OLS, accounting and all original hedge-control intervals replayed before applying new inference.'}


def prepare_study_inference(source_path, calibration_path):
    if Path(source_path).parent.resolve() != Path(calibration_path).parent.resolve():
        raise ValueError('Keep source study and calibration context in the same report directory.')
    source, reference = read_report_reference(source_path, 'hedge_static_control_study')
    calibration, context = read_report_reference(calibration_path, 'sharpe_inference_comparison')
    try:
        verified = verify_hedge_controls(source, Path(source_path).parent)
        protocol = audit_protocol(source, calibration)
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError('Incomplete study or calibration context for inference audit.') from exc
    return {'source': source, 'source_reference': reference, 'calibration_reference': context,
        'calibration_context': {key: calibration[key] for key in ('protocol', 'data_kind', 'is_new_market_validation', 'nominal_joint_coverage')},
        'protocol': protocol, 'source_verification_status': verified['status']}


def _acf(values):
    result = {}
    for lag in LAGS:
        left, right = values[lag:], values[:-lag]
        a, b = left-left.mean(), right-right.mean()
        scale = np.sqrt((a@a)*(b@b))
        result[str(lag)] = float((a@b)/scale) if scale > 0 else None
    return result


def book_diagnostics(values, names):
    centered = values-values.mean(axis=0)
    long_run = bartlett_variance(centered[None], 11)[0]*len(values)/(len(values)-1)
    if (long_run <= 0).any():
        raise ValueError('Nonpositive arithmetic aggregate variance.')
    result = {}
    for j, name in enumerate(names):
        v = values[:, j]
        result[name] = {'monthly_mean': float(v.mean()), 'monthly_sample_std': float(v.std(ddof=1)),
            'scaled_monthly_sharpe_ddof1': float(np.sqrt(12)*v.mean()/v.std(ddof=1)),
            'arithmetic_12month_sum_variance': float(12*long_run[j]),
            'arithmetic_12month_sum_sharpe': float(12*v.mean()/np.sqrt(12*long_run[j])),
            'aggregate_variance_to_iid_ratio': float(long_run[j]/v.var(ddof=1)), 'pearson_acf': _acf(v)}
    return result


def contrast_diagnostics(values, pairs):
    estimates, scores = _score(values[None])
    delta = np.take(scores, [a for a, _ in pairs], axis=2)-np.take(scores, [b for _, b in pairs], axis=2)
    errors = {lag: np.sqrt(bartlett_variance(delta, lag)[0]/len(values)) for lag in (0, 6, 12)}
    if (errors[0] < 1e-12).any():
        raise ValueError('Degenerate paired influence variance.')
    return [{'difference': float(estimates[0, a]-estimates[0, b]), 'score_pearson_acf': _acf(delta[0, :, j]),
        'iid_influence_standard_error': float(errors[0][j]), 'hac6_standard_error': float(errors[6][j]),
        'hac12_standard_error': float(errors[12][j]), 'hac6_to_iid_se_ratio': float(errors[6][j]/errors[0][j]),
        'hac12_to_iid_se_ratio': float(errors[12][j]/errors[0][j])} for j, (a, b) in enumerate(pairs)]


def method_summaries(inference, primary):
    result = {}
    for name, detail in inference.items():
        widths = np.array([b['simultaneous_high_95']-b['simultaneous_low_95'] for b in detail['bands']])
        result[name] = {'primary_interval': detail['bands'][primary], 'primary_joint_width': float(widths[primary]),
            'mean_joint_width': float(widths.mean()), 'minimum_joint_width': float(widths.min()), 'maximum_joint_width': float(widths.max()),
            'primary_to_mean_width_ratio': float(widths[primary]/widths.mean()),
            'positive_joint_indices': [j for j, b in enumerate(detail['bands']) if b['simultaneous_low_95'] > 0],
            'negative_joint_indices': [j for j, b in enumerate(detail['bands']) if b['simultaneous_high_95'] < 0]}
    return result


def run_study_inference(prepared):
    source, p = prepared['source'], prepared['protocol']
    same(audit_protocol(source, prepared['calibration_context']), p, 'fixed audit method protocol')
    names = p['book_order']
    values = np.column_stack([source['books'][name]['monthly']['cost_proxy_adjusted'] for name in names])
    pairs = [(names.index(a), names.index(b)) for a, b in p['contrasts']]
    inference = book_inference_grid(values, pairs, p['methods'], repeats=p['bootstrap_repeats'], seed=p['bootstrap_seed'])
    same([c['paired_sharpe_difference'] for c in source['comparisons']], inference['legacy_b3']['bands'], 'legacy source intervals unchanged')
    primary = p['contrasts'].index(p['primary_comparison'])
    return {'kind': 'study_inference_sensitivity_audit', 'data_kind': source['data_kind'],
        'source_run_id': source['run_id'], 'source_reference': prepared['source_reference'],
        'calibration_reference': prepared['calibration_reference'], 'source_verification_status': prepared['source_verification_status'],
        'protocol': p, 'evaluation_first': source['evaluation_first'], 'evaluation_last': source['evaluation_last'],
        'evaluation_months': len(values), 'book_diagnostics': book_diagnostics(values, names),
        'contrast_diagnostics': contrast_diagnostics(values, pairs), 'inference': inference,
        'method_summary': method_summaries(inference, primary), 'network_calls': 0,
        'is_new_market_validation': False, 'is_tradable_candidate_family': False,
        'limitations': ['Descriptive audit after observing both source performance and simulation calibration. No method selection, new portfolio, return improvement or independent holdout.',
            'All original fifteen contrasts and base-cost return paths are unchanged. Different inference methods can change signs or widths without adding economic evidence.',
            'Studentized intervals remain experimental: v0.20 reduced strong-AR false positives but lost power and did not improve all process families.',
            'Sample autocorrelations and HAC ratios describe this revised historical path, not a test that selects a block length or proves market coverage.',
            'The arithmetic 12-month sum diagnostic assumes a stationary covariance interpretation and uses noisy estimated lag products. It is not compounded annual NAV or a replacement for the saved performance metric.',
            'Only references, diagnostics and interval summaries are saved. Source monthly inputs remain in their original report; all old records and library evidence labels stay intact.']}
