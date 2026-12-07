"""Scalar reference allocation for offline verification and bounded performance comparisons."""

from itertools import combinations
import time
import tracemalloc

import numpy as np

from .factor_mixture import MIX_FACTORS, MIX_RULES
from .mixture_weights import rolling_covariance, shrink_diagonal, simplex_minimum_variance


def reference_minimum_variance(covariance):
    best, weights = np.inf, None
    for size in range(1, len(covariance)+1):
        for active in combinations(range(len(covariance)), size):
            ids = list(active)
            solution = np.linalg.solve(covariance[np.ix_(ids, ids)], np.ones(size))
            local = solution / solution.sum()
            if (local < 0).any():
                continue
            candidate = np.zeros(len(covariance)); candidate[ids] = local
            variance = candidate @ covariance @ candidate
            if variance < best:
                best, weights = variance, candidate
    if weights is None:
        raise ValueError('Reference allocation has no feasible face.')
    return weights


def reference_rolling_minvar(values):
    result = np.full_like(values, np.nan)
    for t in range(61, len(values)):
        sample = values[t-61:t-1]  # 60 observations, last index t-2.
        c = np.cov(sample, rowvar=False, ddof=1)
        result[t] = reference_minimum_variance(.5*c + .5*np.diag(np.diag(c)))
    return result


def reference_mixture_weights(monthly):
    values = monthly[list(MIX_FACTORS)].to_numpy()
    train = values[:312]
    covariance = np.cov(train, rowvar=False, ddof=1)
    weights = {}
    for name, (method, ids) in MIX_RULES.items():
        w = np.zeros_like(values)
        if method in {'single', 'equal'}:
            w[:, ids] = 1/len(ids)
        elif method == 'invvol_frozen':
            inverse = 1/np.std(train[:, ids], axis=0, ddof=1)
            w[:, ids] = inverse/inverse.sum()
        elif method == 'minvar_frozen':
            w[:] = reference_minimum_variance(.5*covariance + .5*np.diag(np.diag(covariance)))
        elif method == 'minvar_rolling':
            w = reference_rolling_minvar(values)
        else:
            w[:] = np.nan
            for t in range(61, len(values)):
                inverse = 1/np.std(values[t-61:t-1], axis=0, ddof=1)
                w[t] = inverse/inverse.sum()
        weights[name] = w
    return weights


def benchmark_mixture_allocation(months=753, repeats=3):
    if not 240 <= months <= 5000 or not 1 <= repeats <= 7:
        raise ValueError('Benchmark requires 240..5000 months and 1..7 repeats.')
    rng = np.random.default_rng(723)
    root = np.linalg.cholesky(np.array([[1., -.4, .1], [-.4, 1., .2], [.1, .2, 1.]]))
    values = rng.normal(size=(months, 3)) @ root.T * [.04, .035, .025]

    def batched():
        covariance = rolling_covariance(values)
        out = np.full_like(values, np.nan)
        out[61:] = simplex_minimum_variance(shrink_diagonal(covariance[61:]))
        return out

    methods = {'batched': batched, 'scalar_refit': lambda: reference_rolling_minvar(values)}
    a, b = batched(), methods['scalar_refit']()
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12, equal_nan=True)
    times = {name: [] for name in methods}
    for trial in range(repeats):
        for name in (list(methods) if trial % 2 == 0 else list(methods)[::-1]):
            start = time.perf_counter(); methods[name](); times[name].append(time.perf_counter()-start)
    peaks = {}
    for name, method in methods.items():
        tracemalloc.start()
        try:
            method(); peaks[name] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    medians = {name: float(np.median(v)) for name, v in times.items()}
    return {'kind': 'mixture_allocation_performance', 'data_kind': 'synthetic', 'months': months,
        'seed': 723, 'repeats': repeats, 'seconds_median': medians, 'seconds_all_trials': times,
        'speedup': medians['scalar_refit']/medians['batched'], 'maximum_weight_difference': float(np.nanmax(abs(a-b))),
        'traced_peak_bytes': peaks, 'limitations': ['Synthetic allocation benchmark, not alpha or source-read evidence.',
            'Includes rolling covariance, fixed shrinkage and constrained allocation; timing excludes source I/O and return inference.',
            'Separate traced runs exclude resident inputs; batching can increase temporary memory. Peaks are not process RSS.']}
