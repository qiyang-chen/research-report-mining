"""Bounded engineering benchmark against the frozen pre-batch bootstrap."""

import hashlib
from pathlib import Path
import time
import tracemalloc

import numpy as np

from .bootstrap_reference import paired_sharpe_intervals as scalar_intervals
from .book_replay import same
from .statistics import paired_sharpe_intervals


def benchmark_bootstrap(months=117, contrasts=15, repetitions=4999, trials=3):
    if not 24 <= months <= 2400 or not 1 <= contrasts <= 64 or not 99 <= repetitions <= 4999 or not 1 <= trials <= 7:
        raise ValueError('Use 24..2400 months, 1..64 contrasts, 99..4999 repetitions and 1..7 trials.')
    rng = np.random.default_rng(846)
    reference = rng.normal(.003, .04, (months, contrasts))
    managed = .8*reference+rng.normal(.001, .02, reference.shape)
    methods = {'scalar_v017': scalar_intervals, 'bounded_batch': paired_sharpe_intervals}
    expected = scalar_intervals(managed, reference, repeats=repetitions)
    times, peaks, observed = {k: [] for k in methods}, {}, {}
    for i in range(trials):
        for name in (list(methods) if i % 2 == 0 else list(methods)[::-1]):
            start = time.perf_counter()
            actual = methods[name](managed, reference, repeats=repetitions)
            times[name].append(time.perf_counter()-start)
            same(expected, actual, 'bootstrap benchmark/full output')
            observed[name] = actual
    for name, method in methods.items():
        tracemalloc.start()
        try:
            actual = method(managed, reference, repeats=repetitions)
            peaks[name] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        same(expected, actual, 'allocation run/full output')
    differences = [abs(expected['bands'][j][k]-observed['bounded_batch']['bands'][j][k]) for j in range(contrasts) for k in expected['bands'][j]]
    medians = {k: float(np.median(v)) for k, v in times.items()}
    return {'kind': 'paired_bootstrap_performance', 'data_kind': 'synthetic', 'equivalence_verified': True,
        'months': months, 'contrasts': contrasts, 'bootstrap_repetitions': repetitions, 'trials': trials,
        'synthetic_seed': 846, 'bootstrap_seed': 109, 'block_length': 3,
        'maximum_band_difference': max(differences), 'seconds_median': medians, 'seconds_all_trials': times,
        'speedup': medians['scalar_v017']/medians['bounded_batch'], 'traced_peak_bytes': peaks,
        'reference_source_sha256': hashlib.sha256((Path(__file__).parent/'bootstrap_reference.py').read_bytes()).hexdigest(),
        'limitations': ['Same random starts and sample standard deviations; no moment subtraction approximation or change to uncertainty definitions.',
            'Each gathered side targets at most 2 MiB, but at least one full resample is required; total allocation includes standard-deviation work arrays and output samples.',
            'Traced allocation is not RSS, and this is a synthetic engineering measurement, not evidence of stronger factor returns.']}
