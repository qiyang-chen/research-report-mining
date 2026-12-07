"""Compute each distinct book's Sharpe influence score once per bootstrap sample."""

import numbers

import numpy as np

from .statistics import _block_batches
from .studentized import _score, bartlett_variance, _interval_result


def validate_book_pairs(returns, pairs):
    values = np.asarray(returns, dtype=float)
    if values.ndim != 2 or not 24 <= values.shape[0] <= 2400 or not 2 <= values.shape[1] <= 128 or not np.isfinite(values).all():
        raise ValueError('Use 24..2400 finite monthly observations and 2..128 book columns.')
    if not isinstance(pairs, (list, tuple)) or not 1 <= len(pairs) <= 64:
        raise ValueError('Use 1..64 explicit paired book indices.')
    for pair in pairs:
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
            or any(isinstance(x, bool) or not isinstance(x, numbers.Integral) or not 0 <= x < values.shape[1] for x in pair)
            or pair[0] == pair[1]):
            raise ValueError('Pairs require two different valid integer book indices.')
    indices = np.asarray(pairs, dtype=int)
    used = np.unique(indices)
    # Keep identity explicit; never merge distinct books just because returns match.
    return values[:, used], np.searchsorted(used, indices)


def _shared_estimate_se(values, pairs, lags):
    ratios, scores = _score(values)
    difference = np.take(scores, pairs[:, 0], axis=2)-np.take(scores, pairs[:, 1], axis=2)
    variance = bartlett_variance(difference, lags)/values.shape[1]
    if not np.isfinite(variance).all() or (variance < 1e-24).any():
        raise ValueError('Degenerate paired influence variance; no variance floor or discarded resample.')
    return ratios[:, pairs[:, 0]]-ratios[:, pairs[:, 1]], np.sqrt(variance)


def studentized_book_intervals(returns, pairs, repeats=999, block_length=12, hac_lags=6, seed=109):
    values, indices = validate_book_pairs(returns, pairs)
    for name, value, low, high in [('repeats', repeats, 99, 4999), ('block_length', block_length, 1, len(values)), ('hac_lags', hac_lags, 0, min(48, len(values)-2))]:
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError('Invalid shared studentized '+name+'.')
    estimates, errors = _shared_estimate_se(values[None], indices, hac_lags)
    observed, standard_errors = estimates[0], errors[0]
    pivots = np.empty((repeats, len(indices)))
    workspace = len(values)*max(values.shape[1], len(indices))*8
    batch = max(1, min(16, (2*1024**2)//(4*workspace)))
    for first, positions in _block_batches(len(values), block_length, repeats, np.random.default_rng(seed), batch):
        estimates, errors = _shared_estimate_se(values[positions], indices, hac_lags)
        pivots[first:first+len(positions)] = (estimates-observed)/errors
    return _interval_result(observed, standard_errors, pivots, len(values), repeats, block_length, hac_lags, seed)


def _se_grid(scores, pairs, lags):
    delta = np.take(scores, pairs[:, 0], axis=2)-np.take(scores, pairs[:, 1], axis=2)
    n = scores.shape[1]
    prefix = np.concatenate((np.zeros_like(delta[:, :1]), np.cumsum(delta, axis=1)), axis=1)
    result = {}
    for lag in lags:
        ends = np.arange(n+lag)
        windows = prefix[:, np.minimum(ends+1, n)]-prefix[:, np.maximum(ends-lag, 0)]
        variance = np.sum(windows*windows, axis=1)/(n*n*(lag+1))
        if not np.isfinite(variance).all() or (variance < 1e-24).any():
            raise ValueError('Degenerate paired influence variance; no variance floor or discarded resample.')
        result[lag] = np.sqrt(variance)
    return result


def _legacy_result(observed, samples, n, repeats, block, seed):
    low, high = np.quantile(samples, [.025, .975], axis=0)
    radius = float(np.quantile(np.max(np.abs(samples-observed), axis=1), .95))
    return {'bands': [{'difference': float(observed[j]), 'pointwise_low_95': float(low[j]), 'pointwise_high_95': float(high[j]),
        'simultaneous_low_95': float(observed[j]-radius), 'simultaneous_high_95': float(observed[j]+radius)} for j in range(len(observed))],
        'family_size': len(observed), 'observations': n, 'joint_radius': radius, 'repetitions': repeats,
        'block_length': block, 'seed': seed,
        'method': 'Paired circular-block percentile Sharpe differences and max-absolute-error joint bands; exploratory'}


def book_inference_grid(returns, pairs, methods, repeats=999, seed=109):
    """Reuse books, resamples and score prefixes within each block-length group."""
    values, indices = validate_book_pairs(returns, pairs)
    if type(repeats) is not int or not 99 <= repeats <= 4999 or not isinstance(methods, dict) or not 1 <= len(methods) <= 8:
        raise ValueError('Use 99..4999 draws and 1..8 explicit inference methods.')
    groups = {}
    for name, spec in methods.items():
        if not isinstance(name, str) or not isinstance(spec, dict) or set(spec) != {'type', 'block_length', 'hac_lags'}:
            raise ValueError('Invalid named inference method schema.')
        block, lag = spec['block_length'], spec['hac_lags']
        if type(block) is not int or not 1 <= block <= len(values) or spec['type'] not in {'unstudentized', 'studentized'}:
            raise ValueError('Invalid method type or block length.')
        if (spec['type'] == 'unstudentized' and lag is not None) or (spec['type'] == 'studentized' and (type(lag) is not int or not 0 <= lag <= min(48, len(values)-2))):
            raise ValueError('Invalid method HAC lag convention.')
        groups.setdefault(block, []).append(name)
    book_estimates, scores = _score(values[None])
    observed = (book_estimates[:, indices[:, 0]]-book_estimates[:, indices[:, 1]])[0]
    all_lags = {s['hac_lags'] for s in methods.values() if s['type'] == 'studentized'}
    original_se = _se_grid(scores, indices, all_lags) if all_lags else {}
    result = {}
    workspace = len(values)*max(values.shape[1], len(indices))*8
    batch = max(1, min(16, (2*1024**2)//(4*workspace)))
    for block, names in groups.items():
        lags = {methods[name]['hac_lags'] for name in names if methods[name]['type'] == 'studentized'}
        arrays = {name: np.empty((repeats, len(indices))) for name in names}
        for first, positions in _block_batches(len(values), block, repeats, np.random.default_rng(seed), batch):
            gathered = values[positions]
            if lags:
                estimates, scores = _score(gathered)
                errors = _se_grid(scores, indices, lags)
            else:
                sd = gathered.std(axis=1, ddof=1)
                if (sd < 1e-12).any():
                    raise ValueError('Degenerate return variance in book inference grid.')
                estimates = np.sqrt(12)*gathered.mean(axis=1)/sd
                errors = {}
            differences = estimates[:, indices[:, 0]]-estimates[:, indices[:, 1]]
            for name in names:
                spec = methods[name]
                arrays[name][first:first+len(positions)] = differences if spec['type'] == 'unstudentized' else (differences-observed)/errors[spec['hac_lags']]
        for name in names:
            spec = methods[name]
            result[name] = (_legacy_result(observed, arrays[name], len(values), repeats, block, seed) if spec['type'] == 'unstudentized' else
                _interval_result(observed, original_se[spec['hac_lags']][0], arrays[name], len(values), repeats, block, spec['hac_lags'], seed))
    return {name: result[name] for name in methods}
