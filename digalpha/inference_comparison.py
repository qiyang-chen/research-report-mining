"""Predeclared paired comparison of old and HAC-studentized Sharpe intervals."""

import numpy as np

from .sharpe_calibration import calibration_protocol, simulate_pair, simulation_streams, _events, _summarize
from .statistics import paired_sharpe_intervals
from .studentized import paired_studentized_intervals


def comparison_protocol(trials=200, bootstrap_repeats=999, seed=48271):
    p = calibration_protocol(trials, bootstrap_repeats, seed)
    p.update({'blocks': [3, 6, 12], 'primary_method': 'studentized_b12_l6', 'legacy_reference': 'legacy_b3',
        'methods': {'legacy_b3': {'type': 'unstudentized', 'block_length': 3, 'hac_lags': None},
            'legacy_b12': {'type': 'unstudentized', 'block_length': 12, 'hac_lags': None},
            'studentized_b6_l6': {'type': 'studentized', 'block_length': 6, 'hac_lags': 6},
            'studentized_b12_l6': {'type': 'studentized', 'block_length': 12, 'hac_lags': 6},
            'studentized_b12_l12': {'type': 'studentized', 'block_length': 12, 'hac_lags': 12}},
        'trace_schema': ['event_bitmask_in_declared_event_order', 'null_mean_joint_half_width_across_contrasts'],
        'studentization': 'HAC delta-method influence scores for paired ddof=1 Sharpe differences; Bartlett lag covariances use n denominator and lags 6 or 12. Re-estimate scores and HAC standard errors inside each resample; invert bootstrap-t pointwise quantiles and max-absolute-t joint critical value.',
        'failure_policy': 'Reject the complete run if any return or paired influence variance degenerates. No floor, discarded draws, adaptive bandwidth, method selection or automatic promotion.',
        'research_timing': 'FOLLOW_UP_AFTER_OBSERVED_CALIBRATION: methods address v0.19 serial-dependence undercoverage. New random stream with the same predeclared process families is not external validation or new market evidence.',
        'selection': 'Report all five methods on the same sample, including null/alternative, width and power; primary b12/l6 fixed before formal simulation. No best-method selection.',
        'hac_source': {'title': 'Newey and West, A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix',
            'url': 'https://www.nber.org/papers/t0055',
            'role': 'Bartlett positive-semidefinite HAC motivation only; paired Sharpe influence scores, fixed lags and bootstrap-t family are explicit project conventions.'}})
    return p


def method_intervals(a, b, spec, repeats, seed):
    kwargs = {'repeats': repeats, 'block_length': spec['block_length'], 'seed': seed}
    if spec['type'] == 'unstudentized':
        return paired_sharpe_intervals(a, b, **kwargs)
    return paired_studentized_intervals(a, b, hac_lags=spec['hac_lags'], **kwargs)


def event_trace(null, alternative):
    # Legacy has one common radius; bootstrap-t has a separate radius per contrast.
    width = null['joint_radius'] if 'joint_radius' in null else float(np.mean(null['joint_radius_by_contrast']))
    return _events({**null, 'joint_radius': width}, alternative)


def paired_coverage_counts(primary, legacy):
    counts = {'both_covered': 0, 'primary_only_covered': 0, 'legacy_only_covered': 0, 'both_missed': 0}
    for p, old in zip(primary, legacy):
        left, right = bool(p[0]&1), bool(old[0]&1)
        key = 'both_covered' if left and right else 'primary_only_covered' if left else 'legacy_only_covered' if right else 'both_missed'
        counts[key] += 1
    counts['coverage_rate_difference'] = (counts['primary_only_covered']-counts['legacy_only_covered'])/len(primary)
    return counts


def run_inference_comparison(protocol, *, progress=None):
    expected = comparison_protocol(protocol['trials'], protocol['bootstrap_repeats'], protocol['seed'])
    if protocol != expected:
        raise ValueError('Comparison protocol must match the fixed inference design.')
    traces, results, paired = {}, {}, {}
    for index, scenario in enumerate(protocol['scenarios']):
        grid = {name: [] for name in protocol['methods']}
        for trial in range(protocol['trials']):
            rng, seed = simulation_streams(protocol['seed'], index, trial)
            a, b, alternative = simulate_pair(scenario, rng)
            for name, spec in protocol['methods'].items():
                null = method_intervals(a, b, spec, protocol['bootstrap_repeats'], seed)
                signal = method_intervals(alternative, b, spec, protocol['bootstrap_repeats'], seed)
                grid[name].append(event_trace(null, signal))
            if progress and ((trial+1) % 20 == 0 or trial+1 == protocol['trials']):
                progress(scenario, trial+1, protocol['trials'])
        traces[scenario] = grid
        results[scenario] = {name: _summarize(trace) for name, trace in grid.items()}
        paired[scenario] = paired_coverage_counts(grid[protocol['primary_method']], grid[protocol['legacy_reference']])
    return {'kind': 'sharpe_inference_comparison', 'data_kind': 'synthetic', 'protocol': protocol,
        'results': results, 'trial_diagnostics': traces, 'paired_primary_vs_legacy': paired,
        'network_calls': 0, 'is_new_market_validation': False, 'nominal_joint_coverage': .95,
        'limitations': ['Same synthetic truth and return-generating families as v0.19, with a fresh predeclared seed. This follow-up does not erase method development after seeing earlier calibration.',
            'Studentization is a proposed inference change, not a factor-return improvement. Original market studies and their interval definitions remain unchanged.',
            'All methods share each simulated sample and bootstrap seed. Paired coverage counts are descriptive, not a corrected test of a chosen winner across the grid.',
            'Wilson intervals quantify independent-trial Monte Carlo uncertainty for each cell, not simultaneous confidence over methods/processes; finite bootstrap Monte Carlo noise also remains.',
            'Widths are averaged over contrasts and trials for comparison; studentized bands have different individual half-widths. Reported power must be read together with false positives and coverage.',
            'No raw simulated returns or bootstrap arrays are saved. Degenerate resamples fail the experiment rather than being silently dropped.']}
