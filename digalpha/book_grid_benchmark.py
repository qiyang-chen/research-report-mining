"""Whole-family benchmark of explicit book/parameter reuse, preserving full outputs."""

import time
import tracemalloc

import numpy as np

from .book_replay import same
from .hedge_controls import control_specs, control_pairs
from .inference_comparison import comparison_protocol, method_intervals
from .studentized_shared import studentized_book_intervals, book_inference_grid


def benchmark_book_grid(repetitions=999, trials=3):
    if type(repetitions) is not int or not 99 <= repetitions <= 1999 or type(trials) is not int or not 1 <= trials <= 5:
        raise ValueError('Use 99..1999 repetitions and 1..5 benchmark trials.')
    names = list(control_specs()); pairs = [(names.index(a), names.index(b)) for a, b in control_pairs()]
    values = np.random.default_rng(75).normal(.003, .04, (117, len(names)))
    a, b = values[:, [x for x, _ in pairs]], values[:, [y for _, y in pairs]]
    settings = comparison_protocol()['methods']
    def independent():
        return {name: method_intervals(a, b, spec, repetitions, 109) for name, spec in settings.items()}
    def shared_books():
        return {name: (studentized_book_intervals(values, pairs, repeats=repetitions, block_length=spec['block_length'], hac_lags=spec['hac_lags'])
            if spec['type'] == 'studentized' else method_intervals(a, b, spec, repetitions, 109)) for name, spec in settings.items()}
    methods = {'expanded_independent': independent, 'shared_books_independent': shared_books,
        'shared_books_and_settings': lambda: book_inference_grid(values, pairs, settings, repeats=repetitions)}
    expected = independent(); times = {name: [] for name in methods}; peaks = {}
    for trial in range(trials):
        for name in (list(methods) if trial % 2 == 0 else list(methods)[::-1]):
            start = time.perf_counter(); result = methods[name](); times[name].append(time.perf_counter()-start)
            same(expected, result, 'complete five-method benchmark')
    for name, method in methods.items():
        tracemalloc.start()
        try:
            result = method(); peaks[name] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        same(expected, result, 'five-method traced allocation')
    medians = {name: float(np.median(values)) for name, values in times.items()}
    return {'kind': 'shared_book_inference_performance', 'data_kind': 'synthetic', 'equivalence_verified': True,
        'months': 117, 'unique_books': len(names), 'contrasts': len(pairs), 'book_order': names, 'contrasts_by_index': pairs,
        'settings': settings, 'bootstrap_repetitions': repetitions, 'trials': trials, 'synthetic_seed': 75, 'bootstrap_seed': 109,
        'seconds_median': medians, 'seconds_all_trials': times, 'traced_peak_bytes': peaks,
        'whole_grid_speedup': medians['expanded_independent']/medians['shared_books_and_settings'],
        'limitations': ['All five inference outputs, not just primary intervals, are compared with the independently invoked v0.20 methods.',
            'This is a synthetic computation benchmark. Distinct book identities are explicit and are not merged based on matching values.',
            'Samples and influence-score prefixes are reused only for identical block length/seed/repetition settings. Uncertainty definitions and random draw order are unchanged.',
            'Several per-method bootstrap arrays coexist within a block group; traced allocation, not process RSS, reports the memory tradeoff.']}
