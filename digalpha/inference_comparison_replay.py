"""Independent aggregation and scalar checks for inference-method experiments."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from .book_replay import same
from .bootstrap_reference import paired_sharpe_intervals as old_intervals
from .calibration import wilson_interval
from .inference_comparison import comparison_protocol
from .sharpe_calibration import simulate_pair, simulation_streams
from .studentized_reference import scalar_studentized_intervals
from .study_inputs import _unique, _nonfinite


def verify_inference_comparison(record, directory):
    saved = record['protocol']
    p = comparison_protocol(saved['trials'], saved['bootstrap_repeats'], saved['seed'])
    same(p, saved, 'fixed comparison protocol')
    ref = record['protocol_reference']
    if set(ref) != {'file', 'sha256', 'bytes'} or not isinstance(ref['file'], str) or not re.fullmatch(r'run-\d{8}T\d{6}Z-[a-f0-9]{8}\.json', ref['file']):
        raise ValueError('Invalid comparison protocol reference.')
    path = Path(directory)/ref['file']
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 128*1024:
        raise ValueError('Comparison protocol must be an ordinary neighboring report at most 128 KiB.')
    with path.open('rb') as stream:
        payload = stream.read(128*1024+1)
    if len(payload) > 128*1024 or len(payload) != ref['bytes'] or hashlib.sha256(payload).hexdigest() != ref['sha256']:
        raise ValueError('Comparison protocol content mismatch.')
    original = json.loads(payload, object_pairs_hook=_unique, parse_constant=_nonfinite)
    same('sharpe_inference_comparison_protocol', original['kind'], 'comparison protocol kind')
    same(path.stem, original['run_id'], 'comparison protocol filename')
    same(p, original['protocol'], 'preregistered comparison protocol')
    same('synthetic', record['data_kind'], 'simulation data kind')
    same(.95, record['nominal_joint_coverage'], 'nominal coverage')
    same(set(p['scenarios']), set(record['trial_diagnostics']), 'complete process family')
    restored, paired, checks = {}, {}, 0
    for index, scenario in enumerate(p['scenarios']):
        grid = record['trial_diagnostics'][scenario]
        same(set(p['methods']), set(grid), 'complete method family')
        restored[scenario] = {}
        for name, spec in p['methods'].items():
            rows = grid[name]
            if not isinstance(rows, list) or len(rows) != p['trials']:
                raise ValueError('Incomplete inference comparison trial rows.')
            counts, width_sum = [0]*7, 0.
            for row in rows:
                if not isinstance(row, list) or len(row) != 2 or type(row[0]) is not int or not 0 <= row[0] < 128:
                    raise ValueError('Invalid inference comparison event bits.')
                if isinstance(row[1], bool) or not isinstance(row[1], (int, float)) or not np.isfinite(row[1]) or row[1] < 0:
                    raise ValueError('Invalid inference comparison mean radius.')
                flags = [bool(row[0] & (1 << k)) for k in range(7)]
                if (flags[0] and flags[1]) or (flags[4] and flags[6]):
                    raise ValueError('Contradictory comparison event bits.')
                for k, flag in enumerate(flags):
                    counts[k] += int(flag)
                width_sum += 2*row[1]
            n = len(rows)
            restored[scenario][name] = {'rates': {event: {'count': counts[k], 'trials': n, 'rate': counts[k]/n,
                'wilson_95': wilson_interval(counts[k], n)} for k, event in enumerate(p['events'])}, 'mean_joint_width': width_sum/n}
            rng, seed = simulation_streams(p['seed'], index, 0)
            a, b, alternative = simulate_pair(scenario, rng)
            kwargs = {'repeats': p['bootstrap_repeats'], 'block_length': spec['block_length'], 'seed': seed}
            method = old_intervals
            if spec['type'] == 'studentized':
                method = scalar_studentized_intervals; kwargs['hac_lags'] = spec['hac_lags']
            null, alt = method(a, b, **kwargs), method(alternative, b, **kwargs)
            nb, ab = null['bands'], alt['bands']
            flags = [all(x['simultaneous_low_95'] <= 0 <= x['simultaneous_high_95'] for x in nb),
                any(x['simultaneous_low_95'] > 0 for x in nb),
                nb[0]['pointwise_low_95'] <= 0 <= nb[0]['pointwise_high_95'],
                any(x['pointwise_low_95'] > 0 for x in nb),
                all(x['simultaneous_low_95'] <= (.5 if k == 0 else 0.) <= x['simultaneous_high_95'] for k, x in enumerate(ab)),
                ab[0]['simultaneous_low_95'] > 0, any(x['simultaneous_low_95'] > 0 for x in ab[1:])]
            radius = sum((x['simultaneous_high_95']-x['simultaneous_low_95'])/2 for x in nb)/len(nb)
            same([sum(int(v)*2**k for k, v in enumerate(flags)), radius], rows[0], 'independent scalar first trial')
            checks += 2
        counts = [0]*4
        for primary, legacy in zip(grid[p['primary_method']], grid[p['legacy_reference']]):
            both = 0 if primary[0]&1 and legacy[0]&1 else 1 if primary[0]&1 else 2 if legacy[0]&1 else 3
            counts[both] += 1
        paired[scenario] = dict(zip(('both_covered', 'primary_only_covered', 'legacy_only_covered', 'both_missed'), counts))
        paired[scenario]['coverage_rate_difference'] = (counts[1]-counts[2])/p['trials']
    same(restored, record['results'], 'all inference comparison rates')
    same(paired, record['paired_primary_vs_legacy'], 'paired coverage discordances')
    return {'kind': 'offline_inference_comparison_replay', 'data_kind': 'synthetic', 'source_run_id': record.get('run_id'),
        'status': 'scalar_aggregation_and_independent_studentized_spot_checks_passed',
        'metric_groups_verified': len(p['scenarios'])*len(p['methods'])*7,
        'trial_rows_checked': len(p['scenarios'])*len(p['methods'])*p['trials'], 'frozen_bootstrap_spot_checks': checks,
        'protocol_reference': ref, 'network_calls': 0, 'is_new_market_validation': False,
        'limitations': ['Recounts all saved events and paired coverage changes, then reruns first trial for every process/method under null and alternative.',
            'Scalar reference uses direct per-contrast lag covariance products, not production rolling sums or influence functions. The data generator and Wilson formula are shared and separately tested.',
            'Remaining trials are saved-diagnostic checks, not a claim to have independently regenerated every simulation.']}
