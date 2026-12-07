"""Frozen v0.17 circular-block Sharpe implementation for engineering equivalence checks."""

import numpy as np


def block_indices(n, length, rng):
    if n < 2 or not 1 <= length <= n:
        raise ValueError("Need at least two observations and a valid block length.")
    starts = rng.integers(0, n, size=(n + length - 1) // length)
    return ((starts[:, None] + np.arange(length)) % n).ravel()[:n]


def paired_sharpe_intervals(managed, reference, repeats=999, block_length=3, seed=109):
    """Paired calendar-block Sharpe differences, including an exploratory joint band.

    The maximum absolute bootstrap estimation error creates a common-width band
    across the fixed family; no studentization or normal/IID p-value is claimed.
    """
    managed, reference = np.asarray(managed, dtype=float), np.asarray(reference, dtype=float)
    if managed.ndim != 2 or managed.shape != reference.shape or managed.shape[0] < 24 or not 1 <= managed.shape[1] <= 64:
        raise ValueError("Sharpe inference needs 24+ paired monthly observations and 1..64 candidates.")
    if not np.isfinite(managed).all() or not np.isfinite(reference).all():
        raise ValueError("Nonfinite paired returns.")
    if not 99 <= repeats <= 4999 or not 1 <= block_length <= len(managed):
        raise ValueError("Invalid Sharpe bootstrap settings.")

    def sharpe(values):
        sd = values.std(axis=0, ddof=1)
        if (sd < 1e-12).any():
            raise ValueError("Degenerate return variance; Sharpe inference is undefined.")
        return np.sqrt(12) * values.mean(axis=0) / sd

    observed = sharpe(managed) - sharpe(reference)
    rng = np.random.default_rng(seed)
    samples = np.empty((repeats, managed.shape[1]))
    for b in range(repeats):
        positions = block_indices(len(managed), block_length, rng)
        samples[b] = sharpe(managed[positions]) - sharpe(reference[positions])
    low, high = np.quantile(samples, [0.025, 0.975], axis=0)
    radius = float(np.quantile(np.abs(samples - observed).max(axis=1), 0.95))
    return {"bands": [{"difference": float(observed[j]), "pointwise_low_95": float(low[j]),
                       "pointwise_high_95": float(high[j]), "simultaneous_low_95": float(observed[j] - radius),
                       "simultaneous_high_95": float(observed[j] + radius)} for j in range(managed.shape[1])],
            "family_size": managed.shape[1], "observations": len(managed), "joint_radius": radius,
            "repetitions": repeats, "block_length": block_length, "seed": seed,
            "method": "Paired circular-block percentile Sharpe differences and max-absolute-error joint bands; exploratory"}
