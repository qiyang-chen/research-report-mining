"""Verify complete library parity and measure full parsing versus verified projections."""

import hashlib
import json
import time
import tracemalloc

import numpy as np

from .library import build_library
from .library_cache import build_library_cached


def library_digest(record):
    value = {k: v for k, v in record.items() if k != 'cache_stats'}
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _research_manifest(store):
    store.usage_bytes()
    paths = sorted(set(store.root.glob('run-*.*')) | set(store.root.glob('plan-*.json')) | set(store.root.glob('feed-*.json')) | set(store.root.glob('review-*.json')))
    manifest = {}
    for path in paths:
        if not path.is_file() or path.stat().st_size > 2 * 1024**2:
            raise ValueError('Unexpected research artifact in benchmark inventory.')
        payload = path.read_bytes()
        manifest[path.name] = {'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}
    return manifest


def benchmark_library(store, cards, repeats=3):
    if not 1 <= repeats <= 7:
        raise ValueError('Use 1..7 library benchmark repetitions.')
    originals = _research_manifest(store)
    baseline = build_library(store, cards)
    expected = library_digest(baseline)
    start = time.perf_counter(); initial = build_library_cached(store, cards); warmup_seconds = time.perf_counter()-start
    if library_digest(initial) != expected:
        raise ValueError('Projection index differs from full source parsing.')
    methods = {'full_parse': lambda: build_library(store, cards), 'verified_projection': lambda: build_library_cached(store, cards)}
    times, last_stats = {k: [] for k in methods}, None
    for trial in range(repeats):
        for name in (list(methods) if trial % 2 == 0 else list(methods)[::-1]):
            start = time.perf_counter(); result = methods[name](); times[name].append(time.perf_counter()-start)
            if library_digest(result) != expected:
                raise ValueError('Source inventory or index changed during the benchmark.')
            if name == 'verified_projection':
                last_stats = result['cache_stats']
    peaks = {}
    for name, method in methods.items():
        tracemalloc.start()
        try:
            result = method(); peaks[name] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        if library_digest(result) != expected:
            raise ValueError('Source inventory or index changed during allocation measurement.')
    medians = {k: float(np.median(v)) for k, v in times.items()}
    if _research_manifest(store) != originals:
        raise ValueError('Original research artifacts changed during the benchmark.')
    return {'kind': 'library_read_performance', 'equivalence_verified': True, 'library_content_sha256': expected,
        'original_artifacts_unchanged': True, 'original_artifact_count': len(originals),
        'original_artifact_bytes': sum(v['bytes'] for v in originals.values()),
        'original_manifest_sha256': hashlib.sha256(json.dumps(originals, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
        'entry_count': baseline['entry_count'], 'evidence_count': baseline['evidence_count'],
        'source_read_stats': baseline['read_stats'], 'initial_cache_stats': initial['cache_stats'],
        'initial_cache_seconds': warmup_seconds, 'warm_cache_stats': last_stats,
        'repeats': repeats, 'seconds_median': medians, 'seconds_all_trials': times,
        'speedup': medians['full_parse']/medians['verified_projection'], 'traced_peak_bytes': peaks,
        'limitations': ['Every source is still read and SHA256 checked. This reduces JSON decoding and transient decoded traces, not source bytes read.',
            'The cache contains rebuildable index projections and is bounded to 2 MiB; original experiments/plans are not changed.',
            'Allocation measurements run separately and are not process RSS. Outputs, not just counts, are compared via canonical full-library digests.',
            'Performance measurement uses this local history and OS cache state; it is not a factor-return experiment.']}
