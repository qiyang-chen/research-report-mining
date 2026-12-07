"""Bounded batched covariance and simplex minimum-variance weights, with no mean forecast."""

import numpy as np


def rolling_covariance(values, window=60, lag=2):
    # A fixed layout keeps reductions identical when pandas block layout changes.
    a = np.ascontiguousarray(values, dtype=float)
    if (a.ndim != 2 or not 2 <= a.shape[1] <= 4 or not 2 <= window <= 120
            or lag not in (1, 2, 3) or len(a) > 5000 or not np.isfinite(a).all()):
        raise ValueError('Need finite 2..4-column returns, at most 5000 months, window 2..120 and lag 1..3.')
    result = np.full((len(a), a.shape[1], a.shape[1]), np.nan)
    count = len(a) - window - lag + 1
    if count <= 0:
        return result
    windows = np.lib.stride_tricks.sliding_window_view(a, window_shape=window, axis=0)
    for start in range(0, count, 128):
        block = windows[start:min(start + 128, count)]
        centered = block - block.mean(axis=-1, keepdims=True)
        covariance = np.einsum('ikn,iln->ikl', centered, centered) / (window - 1)
        result[start+window+lag-1:start+window+lag-1+len(block)] = covariance
    return result


def shrink_diagonal(covariance, intensity=.5):
    c = np.asarray(covariance, float)
    if not 0 <= intensity <= 1 or c.ndim not in (2, 3) or c.shape[-1] != c.shape[-2]:
        raise ValueError('Invalid covariance shrinkage inputs.')
    diagonal = np.diagonal(c, axis1=-2, axis2=-1)
    if not np.isfinite(c).all() or (diagonal <= 0).any() or not np.allclose(c, np.swapaxes(c, -1, -2), rtol=1e-12, atol=1e-15):
        raise ValueError('Finite symmetric covariance with positive diagonal is required.')
    return (1 - intensity) * c + intensity * diagonal[..., :, None] * np.eye(c.shape[-1])


def simplex_minimum_variance(covariance):
    """Exact active-face enumeration for <=4 factors; all dates solved in batches."""
    c = np.asarray(covariance, float)
    single = c.ndim == 2
    if single:
        c = c[None]
    if (c.ndim != 3 or not 2 <= c.shape[-1] <= 4 or c.shape[-2] != c.shape[-1]
            or not 1 <= len(c) <= 5000 or not np.isfinite(c).all()
            or not np.allclose(c, c.swapaxes(-1, -2), rtol=1e-12, atol=1e-15)):
        raise ValueError('Expected 1..5000 finite symmetric covariance matrices with 2..4 factors.')
    try:
        np.linalg.cholesky(c)
    except np.linalg.LinAlgError as exc:
        raise ValueError('Covariance must be positive definite; no hidden diagonal floor.') from exc
    count, p, _ = c.shape
    best = np.full(count, np.inf)
    weights = np.zeros((count, p))
    for mask in range(1, 1 << p):
        ids = np.flatnonzero([(mask >> j) & 1 for j in range(p)])
        sub = c[:, ids[:, None], ids]
        z = np.linalg.solve(sub, np.ones((count, len(ids), 1)))[..., 0]
        local = z / z.sum(axis=1, keepdims=True)
        candidate = np.zeros((count, p)); candidate[:, ids] = local
        feasible = (local >= 0).all(axis=1)
        risk = np.einsum('ni,nij,nj->n', candidate, c, candidate)
        better = feasible & (risk < best)
        weights[better], best[better] = candidate[better], risk[better]
    if not np.isfinite(best).all():
        raise ValueError('No feasible simplex face.')
    return weights[0] if single else weights


def inverse_volatility_weights(covariance):
    diagonal = np.diagonal(np.asarray(covariance, float), axis1=-2, axis2=-1)
    if not np.isfinite(diagonal).all() or (diagonal <= 0).any():
        raise ValueError('Inverse volatility requires positive finite variances.')
    weight = 1 / np.sqrt(diagonal)
    return weight / weight.sum(axis=-1, keepdims=True)
