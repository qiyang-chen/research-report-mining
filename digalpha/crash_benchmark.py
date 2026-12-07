"""Offline expanding-regression benchmark against independent full least-squares refits."""

import time
import tracemalloc

import numpy as np

from .crash_study import expanding_mean_forecast


def refit_forecasts(y, x, lag=2):
    prediction = np.full(len(y), np.nan)
    for t in range(len(y)):
        stop = t - lag + 1
        if stop < 120 or not np.isfinite(x[t]):
            continue
        known = np.isfinite(x[:stop])
        if known.sum() < 120:
            continue
        design = np.column_stack([np.ones(known.sum()), x[:stop][known]])
        coefficient = np.linalg.lstsq(design, y[:stop][known], rcond=None)[0]
        prediction[t] = coefficient @ [1., x[t]]
    return prediction


def benchmark_crash_regression(months=1080, repeats=3):
    if not 240 <= months <= 5000 or not 1 <= repeats <= 7:
        raise ValueError('Benchmark requires 240..5000 months and 1..7 repeats.')
    rng = np.random.default_rng(4802)
    x = (rng.random(months) < .25) * np.exp(rng.normal(0, 1, months))
    x[:24] = np.nan
    y = rng.normal(.006, .05, months)
    methods = {'incremental_centered': lambda: expanding_mean_forecast(y, x, 2)[0],
               'full_lstsq_refit': lambda: refit_forecasts(y, x)}
    actual, expected = methods['incremental_centered'](), methods['full_lstsq_refit']()
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12, equal_nan=True)
    durations = {name: [] for name in methods}
    for trial in range(repeats):
        for name in (list(methods) if trial % 2 == 0 else list(methods)[::-1]):
            start = time.perf_counter(); methods[name](); durations[name].append(time.perf_counter() - start)
    peaks = {}
    for name, method in methods.items():
        tracemalloc.start()
        try:
            method(); peaks[name] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    medians = {name: float(np.median(values)) for name, values in durations.items()}
    return {'kind': 'crash_regression_performance', 'synthetic_only': True, 'months': months, 'seed': 4802,
            'repeats': repeats, 'seconds_median': medians, 'seconds_all_trials': durations,
            'speedup': medians['full_lstsq_refit'] / medians['incremental_centered'],
            'max_forecast_absolute_error': float(np.nanmax(abs(actual - expected))), 'traced_peak_bytes': peaks,
            'limitations': ['Fixed synthetic engineering fixture, not evidence of improved alpha.',
                            'Timing excludes source reading and statistical inference. Peak allocation is a separate traced run, excluding resident inputs, not process RSS.',
                            'Incremental implementation includes coefficient/count traces; reference timing computes forecasts by independently refitting each history.']}
