"""Source-return fidelity and bounded in-memory access benchmarks."""

from dataclasses import replace
import gc
import platform
import statistics
import time
import tracemalloc

import numpy as np
import pandas as pd

from .data import synthetic_panel
from .path_benchmark import compare_path_measures
from .path_signals import path_measures
from .performance import implementation_digest
from .return_source import NativeReturns


def inspect_return_precision(panel):
    if panel.native_returns is None:
        raise ValueError('Precision inspection requires preserved source returns.')
    native = panel.returns
    legacy = replace(panel, native_returns=None)
    restored = legacy.returns
    a, b = native.iloc[1:].to_numpy(), restored.iloc[1:].to_numpy()
    same_one_percent = a == .01
    comparison = compare_path_measures(path_measures(legacy)[0], path_measures(panel)[0], idmag_atol=None)
    return {'kind': 'native_return_precision', 'implementation_sha256': implementation_digest(),
            'data_kind': 'synthetic' if panel.provenance.startswith('SYNTHETIC') else 'research_portfolio',
            'rows': len(native), 'assets': len(native.columns), 'raw_data_retained': False,
            'return_representation': panel.native_returns.describe(),
            'maximum_daily_return_error': float(np.max(abs(a - b))),
            'exactly_changed_daily_cells': int(np.count_nonzero(a != b)),
            'source_plus_one_percent_cells': int(same_one_percent.sum()),
            'distinct_reconstructed_plus_one_percent_values': len(np.unique(b[same_one_percent])),
            'path_comparison': comparison,
            'limitations': ['The parsed source floats are retained exactly after the first rebased row; decimal mathematical exactness beyond source parsing is not claimed.',
                            'This compares source observations with their price round trip, not strategies or new market outcomes. Rank discontinuities can magnify tiny return errors.',
                            'Prices remain the same; the first unobserved return stays missing. Source-native daily returns are held only in a bounded immutable RAM snapshot.',
                            'Every read checks price content and labels. Binding does not certify source authenticity or historical publication timing.']}


def benchmark_return_access(days=5000, assets=100, repeats=3, reads_per_trial=10):
    if type(days) is not int or not 756 <= days <= 5000 or type(assets) is not int or not 20 <= assets <= 300 or type(repeats) is not int or not 1 <= repeats <= 5:
        raise ValueError('Use 756..5000 days, 20..300 assets and 1..5 trials.')
    if type(reads_per_trial) is not int or not 1 <= reads_per_trial <= 50:
        raise ValueError('Use 1..50 accesses per trial.')
    base = synthetic_panel(days, assets, seed=431)
    rng = np.random.default_rng(19)
    values = pd.DataFrame(rng.integers(-300, 301, size=base.close.shape) / 10000,
                          index=base.close.index, columns=base.close.columns)
    legacy = replace(base, close=100 * (1 + values).cumprod())
    source = replace(legacy, native_returns=NativeReturns.bind(legacy.close, values))
    methods = {'source_checked_copy': lambda: source.returns, 'price_pct_change': lambda: legacy.returns}
    timings = {name: [] for name in methods}
    for i in range(repeats):
        for name in (list(methods) if i % 2 == 0 else list(reversed(methods))):
            start = time.perf_counter()
            for _ in range(reads_per_trial):
                result = methods[name]()
                del result
            timings[name].append((time.perf_counter() - start) / reads_per_trial)
    pd.testing.assert_frame_equal(source.returns.iloc[1:], values.iloc[1:], check_exact=True)
    peaks = {}
    for name, method in methods.items():
        gc.collect(); tracemalloc.start()
        try:
            result = method(); peaks[name] = tracemalloc.get_traced_memory()[1]
            del result
        finally:
            tracemalloc.stop()
    median = {name: statistics.median(values) for name, values in timings.items()}
    return {'kind': 'return_access_performance', 'data_kind': 'synthetic', 'raw_data_retained': False,
            'implementation_sha256': implementation_digest(),
            'fixture': {'days': days, 'assets': assets, 'seed': 19, 'repeats': repeats, 'reads_per_trial': reads_per_trial,
                        'source_return_bytes_already_resident': len(source.native_returns._payload),
                        'values_sha256': source.native_returns.values_sha256},
            'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__},
            'median_seconds_per_read': median, 'timings': timings,
            'speedup': median['price_pct_change'] / median['source_checked_copy'],
            'tracemalloc_peak_bytes': peaks,
            'maximum_roundtrip_difference': float(np.max(abs(source.returns.iloc[1:].to_numpy() - legacy.returns.iloc[1:].to_numpy()))),
            'limitations': ['Warm in-memory access only, including exact price-content SHA-256 checks and an independent mutable output copy. No network or disk throughput is measured.',
                            'Traced allocation peaks exclude existing prices and the additional resident immutable source-return bytes, which are reported separately; peaks are not total process RSS.',
                            'Source reads are exact to parsed float values; price-derived output is only approximately equal. This is a fidelity change, not a claim of exact old-output parity.',
                            'No unchecked cache path is used to improve the benchmark.']}
