"""Equivalent full-family target calculation, separate timing and allocation runs."""
import time
import tracemalloc

import numpy as np

from .seasonality_reference import direct_targets
from .seasonality_signals import seasonal_targets


def benchmark_seasonality():
    r=np.random.default_rng(593).normal(.006,.045,(687,49))
    functions={'direct_lags':direct_targets,'shared_prefix':seasonal_targets}
    times={key:[] for key in functions}; peaks={}; outputs={}
    for trial in range(3):
        for key in (list(functions) if trial%2==0 else list(reversed(functions))):
            begin=time.perf_counter(); outputs[key]=functions[key](r); times[key].append(time.perf_counter()-begin)
    for key,fn in functions.items():
        tracemalloc.start()
        try:
            result=fn(r); peaks[key]=tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        for name,value in result[1].items():
            np.testing.assert_allclose(value,outputs['direct_lags'][1][name],rtol=1e-9,atol=1e-11)
    err=max(float(np.max(np.abs(outputs['direct_lags'][1][k]-outputs['shared_prefix'][1][k]))) for k in outputs['direct_lags'][1])
    medians={key:float(np.median(value)) for key,value in times.items()}
    return {'kind':'seasonality_calculation_performance','data_kind':'synthetic',
        'months':687,'industries':49,'books':8,'target_months':447,'trials':3,'seed':593,
        'seconds_median':medians,'speedup':medians['direct_lags']/medians['shared_prefix'],
        'tracemalloc_peak_bytes':peaks,'maximum_target_difference':err,'network_calls':0,
        'limitations':['Full target family compared, including ranks, residual controls and blend; no bootstrap or market-return claim.',
                       'Tracemalloc measures traced allocation, not process RSS. Timing and allocation measured separately.']}
