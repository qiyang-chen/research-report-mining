"""Scalar aggregation and frozen-bootstrap spot checks of simulation diagnostics."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from .book_replay import same
from .bootstrap_reference import paired_sharpe_intervals as scalar_intervals
from .calibration import wilson_interval
from .sharpe_calibration import calibration_protocol, simulate_pair, simulation_streams
from .study_inputs import _unique, _nonfinite


def verify_sharpe_calibration(record, directory):
    saved = record['protocol']
    protocol = calibration_protocol(saved['trials'], saved['bootstrap_repeats'], saved['seed'])
    same(protocol, saved, 'simulation protocol')
    ref = record['protocol_reference']
    if set(ref) != {'file', 'sha256', 'bytes'} or not isinstance(ref['file'], str) or not re.fullmatch(r'run-\d{8}T\d{6}Z-[a-f0-9]{8}\.json', ref['file']):
        raise ValueError('Invalid simulation protocol reference.')
    path = Path(directory)/ref['file']
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 128*1024:
        raise ValueError('Simulation protocol must be an ordinary neighboring report at most 128 KiB.')
    with path.open('rb') as stream:
        payload = stream.read(128*1024+1)
    if len(payload) > 128*1024 or len(payload) != ref['bytes'] or hashlib.sha256(payload).hexdigest() != ref['sha256']:
        raise ValueError('Simulation protocol content mismatch.')
    original = json.loads(payload, object_pairs_hook=_unique, parse_constant=_nonfinite)
    same('sharpe_interval_calibration_protocol', original['kind'], 'protocol kind')
    same(path.stem, original['run_id'], 'protocol filename')
    same(protocol, original['protocol'], 'preregistered protocol')
    same('synthetic', record['data_kind'], 'data kind')
    same(.95, record['nominal_joint_coverage'], 'coverage target')
    scenarios, blocks, events = protocol['scenarios'], [str(b) for b in protocol['blocks']], protocol['events']
    same(set(scenarios), set(record['trial_diagnostics']), 'complete simulation scenarios')
    restored, checked = {}, 0
    for s, scenario in enumerate(scenarios):
        grid = record['trial_diagnostics'][scenario]
        same(set(blocks), set(grid), 'complete simulation blocks')
        restored[scenario] = {}
        for block in blocks:
            trace = grid[block]
            if not isinstance(trace, list) or len(trace) != protocol['trials']:
                raise ValueError('Incomplete simulation trials.')
            counts, radii = [0]*len(events), []
            for row in trace:
                if not isinstance(row, list) or len(row) != 2 or type(row[0]) is not int or not 0 <= row[0] < 2**len(events):
                    raise ValueError('Invalid simulation event bitmask.')
                if isinstance(row[1], bool) or not isinstance(row[1], (int, float)) or not np.isfinite(row[1]) or row[1] < 0:
                    raise ValueError('Invalid simulation joint radius.')
                indicators = [bool(row[0] & (1 << j)) for j in range(len(events))]
                if (indicators[0] and indicators[1]) or (indicators[4] and indicators[6]):
                    raise ValueError('Contradictory simulation coverage/rejection indicators.')
                counts = [value+int(indicators[j]) for j, value in enumerate(counts)]
                radii.append(row[1])
            n = len(trace)
            restored[scenario][block] = {'rates': {name: {'count': counts[j], 'trials': n, 'rate': counts[j]/n,
                'wilson_95': wilson_interval(counts[j], n)} for j, name in enumerate(events)},
                'mean_joint_width': 2*sum(radii)/n}

            # A fresh generator per block yields exactly the first declared trial.
            rng, seed = simulation_streams(protocol['seed'], s, 0)
            a, b, alternative = simulate_pair(scenario, rng)
            null_result = scalar_intervals(a, b, repeats=protocol['bootstrap_repeats'], block_length=int(block), seed=seed)
            alt_result = scalar_intervals(alternative, b, repeats=protocol['bootstrap_repeats'], block_length=int(block), seed=seed)
            null_bands, alt_bands = null_result['bands'], alt_result['bands']
            flags = [all(v['simultaneous_low_95'] <= 0 <= v['simultaneous_high_95'] for v in null_bands),
                any(v['simultaneous_low_95'] > 0 for v in null_bands),
                null_bands[0]['pointwise_low_95'] <= 0 <= null_bands[0]['pointwise_high_95'],
                any(v['pointwise_low_95'] > 0 for v in null_bands),
                all(v['simultaneous_low_95'] <= (.5 if j == 0 else 0.) <= v['simultaneous_high_95'] for j, v in enumerate(alt_bands)),
                alt_bands[0]['simultaneous_low_95'] > 0,
                any(v['simultaneous_low_95'] > 0 for v in alt_bands[1:])]
            mask = sum(int(v)*2**j for j, v in enumerate(flags))
            same([mask, null_result['joint_radius']], trace[0], 'frozen bootstrap first-trial check')
            checked += 2
    same(restored, record['results'], 'all simulation rates and intervals')
    return {'kind': 'offline_sharpe_calibration_replay', 'data_kind': 'synthetic',
        'source_run_id': record.get('run_id'), 'status': 'scalar_aggregation_and_frozen_bootstrap_spot_checks_passed',
        'metric_groups_verified': len(scenarios)*len(blocks)*len(events),
        'trial_rows_checked': len(scenarios)*len(blocks)*protocol['trials'], 'frozen_bootstrap_spot_checks': checked,
        'protocol_reference': ref, 'network_calls': 0, 'is_new_market_validation': False,
        'limitations': ['Recounts all saved trial diagnostics and rates; reruns first trial of every scenario/block under both null and alternative with the frozen scalar bootstrap.',
            'Remaining trials are aggregation checks, not full simulation reruns. Data generation and Wilson formula are shared and separately tested.',
            'Numerical consistency does not make a simulated coverage result apply to all market return processes.']}
