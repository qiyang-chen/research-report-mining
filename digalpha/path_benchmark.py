"""Offline numerical/performance comparison against the frozen 0.8 path calculator."""

import gc
import hashlib
import platform
import statistics
import time
import tracemalloc

import numpy as np
import pandas as pd

from .data import synthetic_panel
from .metrics import average_ranks
from .path_reference import scalar_reference_path_measures
from .path_signals import PATH_RULES, conditional_weights, magnitude_id, path_measures
from .performance import implementation_digest


def _fixture(days, assets):
    panel = synthetic_panel(days, assets, seed=317)
    panel.close.iloc[:, 1] = panel.close.iloc[:, 0]  # Equal paths and ties.
    panel.close.iloc[333:337, 2] = np.nan  # Missing observations, never bridged.
    for t in range(50, days, 20):
        panel.close.iloc[t, 3] = panel.close.iloc[t - 1, 3]  # Exact zero returns.
    panel.close.iloc[:, 4] = panel.close.iloc[0, 4]  # All-zero path: undefined IDZ.
    return panel


def permutation_check():
    """A fixed multiset has one true IDMAG value regardless of observation order."""
    rng = np.random.default_rng(391)
    values = rng.choice([-.03, -.02, -.01, .01, .02, .03], 252)
    permutations = np.column_stack([rng.permutation(values) for _ in range(100)])
    old = []
    for column in permutations.T:
        q = np.minimum(4, np.floor(5 * (average_ranks(abs(column)) - .5) / len(column))).astype(int)
        old.append(float(-np.mean(np.sign(column) * (5 - q) / 15)))
    new = magnitude_id(permutations, np.ones(100))
    return {'permutations': 100, 'observations': 252, 'seed': 391,
            'old_distinct_float_values': len(set(old)), 'new_distinct_float_values': len(set(new)),
            'old_value_range': max(old) - min(old), 'new_value_range': float(np.ptp(new)),
            'canonical_value': float(new[0]),
            'meaning': 'A test of summation invariance for identical finite input return multisets; not price reconstruction, causality or profitability evidence.'}


def compare_path_measures(old, new, *, idmag_atol=1e-14):
    """All unchanged measures must match exactly; canonical IDMAG allows roundoff only."""
    if set(old) != set(new):
        raise ValueError('Path measure families differ.')
    differences = {}
    for name in old:
        if name == 'idmag' and idmag_atol is None:
            pd.testing.assert_frame_equal(old[name].isna(), new[name].isna(), check_exact=True)
        else:
            pd.testing.assert_frame_equal(old[name], new[name], check_exact=name != 'idmag', atol=idmag_atol or 0, rtol=0)
        a, b = old[name].to_numpy(), new[name].to_numpy()
        if np.isinf(a).any() or np.isinf(b).any():
            raise ValueError('Infinite path scores cannot be compared as missing values.')
        finite = np.isfinite(a) & np.isfinite(b)
        differences[name] = float(np.abs(a[finite] - b[finite]).max()) if finite.any() else 0.
    counts = {name: {'changed_months': 0, 'changed_weight_cells': 0, 'maximum_absolute_weight_difference': 0.} for name in PATH_RULES}
    compared, omitted = 0, 0
    for m in old['pret12'].index:
        before = {name: frame.loc[m].to_numpy() for name, frame in old.items()}
        after = {name: frame.loc[m].to_numpy() for name, frame in new.items()}
        common = np.isfinite(np.stack(list(before.values()))).all(axis=0)
        if not np.array_equal(common, np.isfinite(np.stack(list(after.values()))).all(axis=0)):
            raise ValueError('Optimization changed the common formation universe.')
        if common.sum() < 10:
            omitted += 1
            continue
        compared += 1
        for name, (measure, method) in PATH_RULES.items():
            def weights(row):
                pret = row[measure] if method == 'rank' else row['pret12']
                return conditional_weights(pret, row[measure], method, common)
            a, b = weights(before), weights(after)
            delta = np.abs(a - b)
            changed = delta > 1e-14
            if name != 'fip_idmag_tilt' and changed.any():
                raise ValueError('Optimization changed an unaffected portfolio: ' + name)
            counts[name]['changed_months'] += int(changed.any())
            counts[name]['changed_weight_cells'] += int(changed.sum())
            counts[name]['maximum_absolute_weight_difference'] = max(counts[name]['maximum_absolute_weight_difference'], float(delta.max()))
    return {'maximum_measure_difference': differences, 'portfolio_differences': counts,
            'compared_formation_months': compared, 'months_omitted_with_fewer_than_ten_common_assets': omitted,
            'idmag_score_tolerance': idmag_atol,
            'interpretation': ('Compares parsed-source versus reconstructed daily returns; IDMAG input ties can change scores and weights materially.' if idmag_atol is None else
                               'IDMAG ties can change weights despite tiny numeric score differences; this is a versioned numerical correction, not full output parity.')}


def benchmark_path_calculation(days=5000, assets=100, repeats=3):
    if type(days) is not int or not 756 <= days <= 5000 or type(assets) is not int or not 20 <= assets <= 300 or type(repeats) is not int or not 1 <= repeats <= 5:
        raise ValueError('Use 756..5000 days, 20..300 assets and 1..5 repeats.')
    panel = _fixture(days, assets)
    methods = {'batched_integer': path_measures, 'scalar_float_reference': scalar_reference_path_measures}
    timings = {name: [] for name in methods}
    output = {}
    for repeat in range(repeats):
        for name in (list(methods) if repeat % 2 == 0 else list(reversed(methods))):
            start = time.perf_counter(); output[name] = methods[name](panel)
            timings[name].append(time.perf_counter() - start)
    comparison = compare_path_measures(output['scalar_float_reference'][0], output['batched_integer'][0])
    if output['scalar_float_reference'][1]['coverage'] != output['batched_integer'][1]['coverage']:
        raise ValueError('Path coverage audit changed.')
    del output
    peaks = {}
    for name, method in methods.items():
        gc.collect(); tracemalloc.start()
        try:
            result = method(panel)
            peaks[name] = tracemalloc.get_traced_memory()[1]
            del result
        finally:
            tracemalloc.stop()
    median = {name: statistics.median(values) for name, values in timings.items()}
    fingerprint = hashlib.sha256(panel.close.index.asi8.tobytes() + panel.close.to_numpy().tobytes()).hexdigest()
    return {'kind': 'path_calculation_performance', 'data_kind': 'synthetic',
            'implementation_sha256': implementation_digest(), 'raw_data_retained': False,
            'fixture': {'days': days, 'assets': assets, 'seed': 317, 'repeats': repeats, 'price_and_date_sha256': fingerprint,
                        'features': ['duplicated_price_path', 'missing_price_block', 'zero_return_days', 'all_zero_path']},
            'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__},
            'median_seconds': median, 'timings': timings, 'speedup': median['scalar_float_reference'] / median['batched_integer'],
            'tracemalloc_peak_bytes': peaks, 'traced_peak_reduction_fraction': 1 - peaks['batched_integer'] / peaks['scalar_float_reference'],
            'comparison': comparison, 'permutation_check': permutation_check(),
            'limitations': ['Compares all five path measures on identical in-memory synthetic prices; no financial result or throughput claim about downloads.',
                            'Frozen scalar reference preserves the actual 0.8/0.9 floating IDMAG arithmetic. Integer aggregation changes theoretical ties, so tiny score differences do not imply identical targets.',
                            'CPU timing excludes fixture construction, diagnostics, network and memory tracing. Trial order alternates; peak allocations exclude resident input panels and are not process RSS.',
                            'Int32 prefix counts are safe under the two-million-cell production budget. DataFrame ranks batch columns within each annual window; missing and zero observations retain their definitions.']}
