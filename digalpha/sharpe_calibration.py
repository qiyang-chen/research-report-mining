"""Known-truth controls for the exact descriptive Sharpe inference used in studies."""

import numpy as np

from .calibration import wilson_interval
from .statistics import paired_sharpe_intervals

SCENARIOS = ('gaussian_iid', 'gaussian_ar60', 'student5_ar60', 'gaussian_sv95')
BLOCKS = (1, 3, 6, 12, 24)
EVENTS = ('null_joint_coverage', 'null_any_joint_positive', 'null_primary_pointwise_coverage',
          'null_any_pointwise_positive', 'alternative_joint_coverage',
          'alternative_first_joint_positive', 'alternative_other_joint_positive')


def calibration_protocol(trials=200, bootstrap_repeats=999, seed=37119):
    for name, value, low, high in [('trials', trials, 10, 200), ('bootstrap_repeats', bootstrap_repeats, 99, 1999), ('seed', seed, 0, 2**32-1)]:
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f'Use integer {name} in {low}..{high}.')
    return {'trials': trials, 'bootstrap_repeats': bootstrap_repeats, 'seed': seed,
        'months': 117, 'contrasts': 15, 'blocks': list(BLOCKS), 'scenarios': list(SCENARIOS),
        'burn_in': 512, 'reference_monthly_sigma': .04, 'null_scaled_monthly_sharpe': .5,
        'managed_sigma_range': [.02, .06], 'common_loading_range': [.2, .9],
        'alternative_first_sharpe_increment': .5,
        'statistic': 'sqrt(12)*monthly arithmetic mean/monthly standard deviation; population differences known analytically. Not the Sharpe ratio of aggregated annual returns under serial dependence.',
        'truth': 'Every null contrast has difference 0; the alternative adds sigma[0]*0.5/sqrt(12) to managed column 0 only, so truth is [0.5,0,...].',
        'processes': {'gaussian_iid': 'Independent unit-variance Gaussian innovations.',
            'gaussian_ar60': 'AR(1) rho=0.6, innovation multiplied by sqrt(1-rho^2), 512 burn-in observations.',
            'student5_ar60': 'Same AR(1), Student-t(5) innovations standardized by sqrt(3/5). Finite variance and fourth moment.',
            'gaussian_sv95': 'Common stationary log variance x with AR(1) rho=0.95 and variance 1. Gaussian shocks multiplied by exp(x/2-1/4), hence unconditional variance 1; zero return autocorrelation but clustered volatility.'},
        'pairing': 'Independent standardized components z; reference uses z0; managed j uses loading[j]*z0+sqrt(1-loading[j]^2)*z[j+1]. Fixed unequal sigmas, means sigma*0.5/sqrt(12).',
        'random_streams': 'SeedSequence([seed, scenario_index, trial_index, 0]) for data; branch 1 generates the bootstrap seed. The same bootstrap seed pairs null/alternative and all block lengths.',
        'trace_schema': ['event_bitmask_in_declared_event_order', 'null_joint_radius'], 'events': list(EVENTS),
        'selection': 'No scenario/block/seed is selected using results. Fixed full grid, no changes to historical market intervals.',
        'method_source': {'title': 'Andrew W. Lo (MIT), The Statistics of Sharpe Ratios (2002)',
            'url': 'https://rpc.cfainstitute.org/research/financial-analysts-journal/2002/the-statistics-of-sharpe-ratios',
            'role': 'Motivation for dependence-aware inference and distinguishing monthly scaling from time aggregation; simulation design and existing bootstrap are project conventions, not a replication of the paper.'}}


def simulation_streams(seed, scenario_index, trial_index):
    rng = np.random.default_rng(np.random.SeedSequence([seed, scenario_index, trial_index, 0]))
    bootstrap_seed = int(np.random.SeedSequence([seed, scenario_index, trial_index, 1]).generate_state(1)[0])
    return rng, bootstrap_seed


def _ar_path(innovations, rho, initial):
    state = np.asarray(initial, dtype=float).copy()
    output = np.empty_like(innovations)
    scale = np.sqrt(1-rho*rho)
    for i, shock in enumerate(innovations):
        state = rho*state+scale*shock
        output[i] = state
    return output


def simulate_pair(scenario, rng, months=117, contrasts=15):
    if scenario not in SCENARIOS or not 24 <= months <= 100000 or not 1 <= contrasts <= 64:
        raise ValueError('Invalid bounded calibration sample.')
    n, width = months+512, contrasts+1
    shocks = rng.standard_t(5, size=(n, width))*np.sqrt(3/5) if scenario == 'student5_ar60' else rng.normal(size=(n, width))
    if scenario in ('gaussian_ar60', 'student5_ar60'):
        shocks = _ar_path(shocks, .6, rng.normal(size=width))
    elif scenario == 'gaussian_sv95':
        log_variance = _ar_path(rng.normal(size=(n, 1)), .95, rng.normal(size=1))
        shocks *= np.exp(.5*log_variance-.25)
    z = shocks[-months:]
    sigma = np.linspace(.02, .06, contrasts)
    loading = np.linspace(.2, .9, contrasts)
    reference = np.broadcast_to(.04*(z[:, :1]+.5/np.sqrt(12)), (months, contrasts)).copy()
    managed = sigma*(loading*z[:, :1]+np.sqrt(1-loading**2)*z[:, 1:]+.5/np.sqrt(12))
    alternative = managed.copy()
    alternative[:, 0] += sigma[0]*.5/np.sqrt(12)
    return managed, reference, alternative


def _events(null_result, alternative_result):
    null, alternative = null_result['bands'], alternative_result['bands']
    truth = [.5]+[0.]*(len(alternative)-1)
    values = [all(b['simultaneous_low_95'] <= 0 <= b['simultaneous_high_95'] for b in null),
        any(b['simultaneous_low_95'] > 0 for b in null),
        null[0]['pointwise_low_95'] <= 0 <= null[0]['pointwise_high_95'],
        any(b['pointwise_low_95'] > 0 for b in null),
        all(b['simultaneous_low_95'] <= t <= b['simultaneous_high_95'] for b, t in zip(alternative, truth)),
        alternative[0]['simultaneous_low_95'] > 0,
        any(b['simultaneous_low_95'] > 0 for b in alternative[1:])]
    return [sum(int(value) << i for i, value in enumerate(values)), null_result['joint_radius']]


def _summarize(trace):
    n = len(trace)
    rates = {}
    for i, name in enumerate(EVENTS):
        count = sum(bool(row[0] & (1 << i)) for row in trace)
        rates[name] = {'count': count, 'trials': n, 'rate': count/n, 'wilson_95': wilson_interval(count, n)}
    return {'rates': rates, 'mean_joint_width': float(2*np.mean([row[1] for row in trace]))}


def run_sharpe_calibration(protocol, *, progress=None):
    expected = calibration_protocol(protocol['trials'], protocol['bootstrap_repeats'], protocol['seed'])
    if protocol != expected:
        raise ValueError('Simulation protocol must match the fixed calibration design.')
    traces, results = {}, {}
    for s, scenario in enumerate(SCENARIOS):
        grid = {str(block): [] for block in BLOCKS}
        for trial in range(protocol['trials']):
            rng, bootstrap_seed = simulation_streams(protocol['seed'], s, trial)
            managed, reference, alternative = simulate_pair(scenario, rng)
            for block in BLOCKS:
                kwargs = {'repeats': protocol['bootstrap_repeats'], 'block_length': block, 'seed': bootstrap_seed}
                null_result = paired_sharpe_intervals(managed, reference, **kwargs)
                alternative_result = paired_sharpe_intervals(alternative, reference, **kwargs)
                grid[str(block)].append(_events(null_result, alternative_result))
            if progress and ((trial+1) % 20 == 0 or trial+1 == protocol['trials']):
                progress(scenario, trial+1, protocol['trials'])
        traces[scenario] = grid
        results[scenario] = {block: _summarize(trace) for block, trace in grid.items()}
    return {'kind': 'sharpe_interval_calibration', 'data_kind': 'synthetic', 'protocol': protocol,
        'results': results, 'trial_diagnostics': traces, 'network_calls': 0, 'is_new_market_validation': False,
        'nominal_joint_coverage': .95,
        'limitations': ['Known-truth synthetic inference control; no new factor or market evidence, and no strategy is selected.',
            'The same generated sample is used across block lengths and null/alternative, so cells are dependent. Wilson intervals quantify finite independent simulation-trial uncertainty per cell, not simultaneous confidence over the grid.',
            'Gaussian and Student innovations are unbounded synthetic arithmetic excess returns, not executable asset paths; no compounding or bankruptcy interpretation.',
            'Monthly sqrt(12) scaling is the exact existing reported statistic, not a serial-correlation-corrected annual-return Sharpe ratio.',
            'Finite trials and finite bootstrap repetitions cannot certify universal coverage, and long blocks leave few effective chunks.',
            'Only compact trial indicators/radii are saved; generated returns and bootstrap matrices stay in memory. Research history and prior market conclusions are not rewritten.']}
