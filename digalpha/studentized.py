"""Paired Sharpe bootstrap-t with Bartlett HAC influence-function standard errors."""

import numpy as np

from .statistics import _block_batches


def _score(values):
    """Batch x time x contrast; retain the existing ddof=1 point statistic."""
    n = values.shape[1]
    mean = values.mean(axis=1, keepdims=True)
    centered = values-mean
    sigma = np.sqrt(np.mean(centered*centered, axis=1, keepdims=True))
    if not np.isfinite(sigma).all() or (sigma < 1e-12).any():
        raise ValueError('Degenerate return variance; studentized Sharpe is undefined.')
    z = centered/sigma
    scale = np.sqrt(12*(n-1)/n)
    estimate = (scale*mean/sigma)[:, 0, :]
    influence = scale*(z-.5*(mean/sigma)*(z*z-1))
    influence -= influence.mean(axis=1, keepdims=True)
    if not np.isfinite(estimate).all() or not np.isfinite(influence).all():
        raise ValueError('Nonfinite Sharpe influence values.')
    return estimate, influence


def bartlett_variance(influence, lags):
    """Diagonal long-run variance via zero-padded rolling sums, no covariance matrix.

    sum_t(window_sum[t]^2)/(n*(lags+1)) equals gamma0 +
    2*sum_k(1-k/(lags+1))*gammak, gammak=sum(psi[t]*psi[t-k])/n.
    The square-sum form is nonnegative and needs one cumulative sum.
    """
    values = np.asarray(influence, dtype=float)
    if values.ndim != 3 or values.shape[1] < 2 or not np.isfinite(values).all():
        raise ValueError('HAC influence input must be finite batch/time/contrast values.')
    n = values.shape[1]
    if isinstance(lags, bool) or not isinstance(lags, int) or not 0 <= lags < n:
        raise ValueError('Invalid Bartlett lag count.')
    prefix = np.concatenate((np.zeros_like(values[:, :1]), np.cumsum(values, axis=1)), axis=1)
    ends = np.arange(n+lags)
    windows = prefix[:, np.minimum(ends+1, n)]-prefix[:, np.maximum(ends-lags, 0)]
    return np.sum(windows*windows, axis=1)/(n*(lags+1))


def _estimate_se(a, b, lags):
    left, left_score = _score(a)
    right, right_score = _score(b)
    variance = bartlett_variance(left_score-right_score, lags)/a.shape[1]
    if not np.isfinite(variance).all() or (variance < 1e-24).any():
        raise ValueError('Degenerate paired influence variance; no variance floor or discarded resample.')
    return left-right, np.sqrt(variance)


def paired_studentized_intervals(managed, reference, repeats=999, block_length=12, hac_lags=6, seed=109):
    a, b = np.asarray(managed, dtype=float), np.asarray(reference, dtype=float)
    if a.ndim != 2 or a.shape != b.shape or not 24 <= a.shape[0] <= 2400 or not 1 <= a.shape[1] <= 64:
        raise ValueError('Use 24..2400 paired monthly observations and 1..64 contrasts.')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite paired returns.')
    for name, value, low, high in [('repeats', repeats, 99, 4999), ('block_length', block_length, 1, len(a)), ('hac_lags', hac_lags, 0, min(48, len(a)-2))]:
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError('Invalid studentized '+name+'.')
    observed, standard_errors = _estimate_se(a[None], b[None], hac_lags)
    observed, standard_errors = observed[0], standard_errors[0]
    pivots = np.empty((repeats, a.shape[1]))
    # Several input/score/prefix arrays coexist. This limits one batch, not process RSS.
    batch = max(1, min(16, (2*1024**2)//(4*a.nbytes)))
    for first, positions in _block_batches(len(a), block_length, repeats, np.random.default_rng(seed), batch):
        estimates, errors = _estimate_se(a[positions], b[positions], hac_lags)
        pivots[first:first+len(positions)] = (estimates-observed)/errors
    return _interval_result(observed, standard_errors, pivots, len(a), repeats, block_length, hac_lags, seed)


def _interval_result(observed, standard_errors, pivots, observations, repeats, block_length, hac_lags, seed):
    low, high = np.quantile(pivots, [.025, .975], axis=0)
    critical = float(np.quantile(np.max(np.abs(pivots), axis=1), .95))
    radii = critical*standard_errors
    return {'bands': [{'difference': float(observed[j]), 'pointwise_low_95': float(observed[j]-high[j]*standard_errors[j]),
                'pointwise_high_95': float(observed[j]-low[j]*standard_errors[j]),
                'simultaneous_low_95': float(observed[j]-radii[j]), 'simultaneous_high_95': float(observed[j]+radii[j])}
                for j in range(len(observed))],
        'standard_errors': standard_errors.tolist(), 'joint_radius_by_contrast': radii.tolist(), 'joint_critical': critical,
        'family_size': len(observed), 'observations': observations, 'repetitions': repeats, 'block_length': block_length,
        'hac_lags': hac_lags, 'seed': seed,
        'method': 'Paired circular-block bootstrap-t with Bartlett HAC Sharpe influence scores; max-absolute studentized family, exploratory',
        'conventions': 'Same ddof=1 descriptive Sharpe; influence delta method scaled by sqrt((n-1)/n). Biased lag covariances use denominator n. HAC re-estimated within each resample. No prewhitening, lag selection, variance floor, discarded draws or claim of universal finite-sample coverage.'}
