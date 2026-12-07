"""Exploratory dependence-aware uncertainty; no IID t-test over overlapping labels."""

import numpy as np


def block_indices(n, length, rng):
    if n < 2 or not 1 <= length <= n:
        raise ValueError("Need at least two observations and a valid block length.")
    starts = rng.integers(0, n, size=(n + length - 1) // length)
    return ((starts[:, None] + np.arange(length)) % n).ravel()[:n]


def max_stat_bootstrap(returns, repeats=499, block_length=3, seed=101):
    """One-sided, zero-mean circular-block max-t bootstrap over a fixed candidate set.

    Joint time resampling preserves candidate dependence. This is exploratory
    family-wise calibration, not a guarantee under nonstationarity or repeated studies.
    """
    values = np.asarray(returns, dtype=float)
    if values.ndim != 2 or values.shape[0] < 6 or not np.isfinite(values).all():
        raise ValueError("Bootstrap needs at least six complete observations per candidate.")
    if not 99 <= repeats <= 4999:
        raise ValueError("Use 99..4999 bootstrap repetitions.")
    n, candidates = values.shape
    if not candidates or candidates > 64:
        raise ValueError("Use 1..64 predeclared candidates.")
    if not 1 <= block_length <= n:
        raise ValueError("Invalid bootstrap block length.")
    scale = np.maximum(values.std(axis=0, ddof=1) / np.sqrt(n), 1e-12)
    observed = values.mean(axis=0) / scale
    centered = values - values.mean(axis=0)
    rng = np.random.default_rng(seed)
    maxima = np.empty(repeats)
    for b in range(repeats):
        sample = centered[block_indices(n, block_length, rng)]
        standard_error = np.maximum(sample.std(axis=0, ddof=1) / np.sqrt(n), 1e-12)
        maxima[b] = np.max(sample.mean(axis=0) / standard_error)
    adjusted = (1 + (maxima[:, None] >= observed).sum(axis=0)) / (repeats + 1)
    return {"observed_t": observed.tolist(), "familywise_p": adjusted.tolist(),
            "repetitions": repeats, "block_length": block_length, "seed": seed,
            "method": "one-sided centered circular-block max-t across all candidates"}


def mean_confidence_interval(values, repeats=999, block_length=3, seed=103):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 6 or not np.isfinite(values).all():
        return {"mean": float(np.mean(values)) if len(values) and np.isfinite(values).all() else None,
                "low_95": None, "high_95": None, "observations": len(values)}
    if not 99 <= repeats <= 4999:
        raise ValueError("Use 99..4999 bootstrap repetitions.")
    rng = np.random.default_rng(seed)
    samples = [values[block_indices(len(values), min(block_length, len(values)), rng)].mean()
               for _ in range(repeats)]
    low, high = np.quantile(samples, [0.025, 0.975])
    return {"mean": float(values.mean()), "low_95": float(low), "high_95": float(high),
            "observations": len(values), "block_length": block_length, "repetitions": repeats}


def simultaneous_mean_bands(values, repeats=999, block_length=3, seed=107):
    """Two-sided exploratory joint bands over fully observed fixed grid columns.

    Uses the maximum absolute centered bootstrap mean, scaled by the original
    standard error. Incomplete columns are explicitly excluded, never imputed or
    described as family-wise corrected. Common resamples preserve cross-cell and
    within-block time dependence.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[0] < 6 or not 1 <= values.shape[1] <= 768:
        raise ValueError("Use at least six dates and 1..768 diagnostic columns.")
    if not 99 <= repeats <= 4999 or not 1 <= block_length <= len(values):
        raise ValueError("Invalid simultaneous-band bootstrap settings.")
    complete = np.isfinite(values).all(axis=0)
    indices = np.flatnonzero(complete)
    bands = [None] * values.shape[1]
    if not len(indices):
        return {"bands": bands, "covered_columns": [], "excluded_columns": list(range(values.shape[1])),
                "critical_value": None, "family_size": 0}
    sample = values[:, complete]
    means = sample.mean(axis=0)
    errors = sample.std(axis=0, ddof=1) / np.sqrt(len(sample))
    centered = sample - means
    rng = np.random.default_rng(seed)
    maxima = np.empty(repeats)
    for b in range(repeats):
        resampled = centered[block_indices(len(sample), block_length, rng)]
        maxima[b] = np.max(np.abs(resampled.mean(axis=0)) / np.maximum(errors, 1e-12))
    critical = float(np.quantile(maxima, 0.95))
    for j, original in enumerate(indices):
        bands[int(original)] = {"mean": float(means[j]), "low_95": float(means[j] - critical * errors[j]),
                                "high_95": float(means[j] + critical * errors[j])}
    return {"bands": bands, "covered_columns": indices.tolist(),
            "excluded_columns": np.flatnonzero(~complete).tolist(),
            "critical_value": critical, "family_size": int(complete.sum()),
            "repetitions": repeats, "block_length": block_length, "seed": seed,
            "method": "two-sided joint centered circular-block standardized-mean bands; complete cells only"}


def _block_batches(n, length, repeats, rng, batch_size):
    """Same random starts/order as scalar block_indices, grouped in bounded batches."""
    count = (n+length-1)//length
    offsets = np.arange(length)
    for first in range(0, repeats, batch_size):
        size = min(batch_size, repeats-first)
        starts = rng.integers(0, n, size=(size, count))
        positions = ((starts[..., None]+offsets) % n).reshape(size, count*length)[:, :n]
        yield first, positions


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

    def sharpe(values, axis=0):
        sd = values.std(axis=axis, ddof=1)
        if (sd < 1e-12).any():
            raise ValueError("Degenerate return variance; Sharpe inference is undefined.")
        return np.sqrt(12) * values.mean(axis=axis) / sd

    observed = sharpe(managed) - sharpe(reference)
    rng = np.random.default_rng(seed)
    samples = np.empty((repeats, managed.shape[1]))
    # Each gathered side targets <=2 MiB; std also allocates a centered temporary.
    # At least one resample is required. Large callers still pay one sample's size.
    batch_size = max(1, min(64, (2*1024**2)//managed.nbytes))
    for first, positions in _block_batches(len(managed), block_length, repeats, rng, batch_size):
        samples[first:first+len(positions)] = sharpe(managed[positions], axis=1) - sharpe(reference[positions], axis=1)
    low, high = np.quantile(samples, [0.025, 0.975], axis=0)
    radius = float(np.quantile(np.abs(samples - observed).max(axis=1), 0.95))
    return {"bands": [{"difference": float(observed[j]), "pointwise_low_95": float(low[j]),
                       "pointwise_high_95": float(high[j]), "simultaneous_low_95": float(observed[j] - radius),
                       "simultaneous_high_95": float(observed[j] + radius)} for j in range(managed.shape[1])],
            "family_size": managed.shape[1], "observations": len(managed), "joint_radius": radius,
            "repetitions": repeats, "block_length": block_length, "seed": seed,
            "method": "Paired circular-block percentile Sharpe differences and max-absolute-error joint bands; exploratory"}
