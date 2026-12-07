"""Numerically verify and time equivalent scalar/batch studentized implementations."""

import hashlib
from pathlib import Path
import time
import tracemalloc

import numpy as np

from .book_replay import same
from .statistics import paired_sharpe_intervals
from .studentized import paired_studentized_intervals
from .studentized_reference import scalar_studentized_intervals


def benchmark_studentized(repetitions=999, trials=3):
    if type(repetitions) is not int or not 99 <= repetitions <= 1999 or type(trials) is not int or not 1 <= trials <= 5:
        raise ValueError('Use 99..1999 repetitions and 1..5 benchmark trials.')
    rng = np.random.default_rng(169)
    a = rng.normal(.003, .04, (117, 15)); b = .5*a+rng.normal(.003, .03, a.shape)
    methods = {'scalar_studentized': scalar_studentized_intervals, 'batched_studentized': paired_studentized_intervals,
               'legacy_unstudentized_b12': paired_sharpe_intervals}
    kwargs = {'repeats': repetitions, 'block_length': 12, 'seed': 109}
    expected = scalar_studentized_intervals(a, b, **kwargs)
    times, peaks, actual = {k: [] for k in methods}, {}, None
    for trial in range(trials):
        for name in (list(methods) if trial % 2 == 0 else list(methods)[::-1]):
            start = time.perf_counter(); result = methods[name](a, b, **kwargs); times[name].append(time.perf_counter()-start)
            if name != 'legacy_unstudentized_b12':
                same(expected, result, 'studentized complete numerical equivalence')
            if name == 'batched_studentized':
                actual = result
    for name, method in methods.items():
        tracemalloc.start()
        try:
            result = method(a, b, **kwargs); peaks[name] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        if name != 'legacy_unstudentized_b12':
            same(expected, result, 'studentized traced allocation run')
    medians = {k: float(np.median(v)) for k, v in times.items()}
    return {'kind': 'studentized_bootstrap_performance', 'data_kind': 'synthetic', 'equivalence_verified': True,
        'months': 117, 'contrasts': 15, 'bootstrap_repetitions': repetitions, 'block_length': 12, 'hac_lags': 6,
        'synthetic_seed': 169, 'bootstrap_seed': 109, 'trials': trials,
        'maximum_band_difference': max(abs(v-actual['bands'][j][k]) for j, band in enumerate(expected['bands']) for k, v in band.items()),
        'seconds_median': medians, 'seconds_all_trials': times, 'traced_peak_bytes': peaks,
        'equivalent_studentized_speedup': medians['scalar_studentized']/medians['batched_studentized'],
        'studentized_to_legacy_time_ratio': medians['batched_studentized']/medians['legacy_unstudentized_b12'],
        'reference_source_sha256': hashlib.sha256((Path(__file__).parent/'studentized_reference.py').read_bytes()).hexdigest(),
        'limitations': ['Only scalar versus batched studentized methods have identical definitions and verified full-output equivalence.',
            'Legacy unstudentized is a different statistic/interval, timed solely to show the added inference cost; no numerical equivalence to it is claimed.',
            'Traced peaks are temporary Python/NumPy allocations, not RSS. A faster HAC computation does not establish coverage or market alpha.']}
