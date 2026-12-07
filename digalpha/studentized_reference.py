"""Independent scalar bootstrap-t reference with direct lag products."""

import numpy as np

from .bootstrap_reference import block_indices


def scalar_estimate_se(a, b, lags):
    n, k = a.shape
    estimates, errors = [], []
    for j in range(k):
        influences, ratios = [], []
        for values in (a[:, j], b[:, j]):
            mean = float(np.mean(values))
            sd = float(np.std(values, ddof=1))
            sigma = sd*np.sqrt((n-1)/n)
            if sd < 1e-12:
                raise ValueError('Degenerate return variance.')
            ratios.append(np.sqrt(12)*mean/sd)
            # Derivative wrt mean and second centered moment, computed separately.
            deviation = values-mean
            psi = np.sqrt(12*(n-1)/n)*(deviation/sigma - mean*(deviation**2-sigma**2)/(2*sigma**3))
            influences.append(psi-np.mean(psi))
        delta = influences[0]-influences[1]
        long_run = float(delta@delta)/n
        for lag in range(1, lags+1):
            long_run += 2*(1-lag/(lags+1))*float(delta[lag:]@delta[:-lag])/n
        if not np.isfinite(long_run) or long_run/n < 1e-24:
            raise ValueError('Degenerate paired influence variance.')
        estimates.append(float(ratios[0]-ratios[1]))
        errors.append(float(np.sqrt(long_run/n)))
    return np.array(estimates), np.array(errors)


def scalar_studentized_intervals(a, b, repeats=999, block_length=12, hac_lags=6, seed=109):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    estimate, se = scalar_estimate_se(a, b, hac_lags)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(repeats):
        ix = block_indices(len(a), block_length, rng)
        resampled, resampled_se = scalar_estimate_se(a[ix], b[ix], hac_lags)
        samples.append((resampled-estimate)/resampled_se)
    samples = np.array(samples)
    low, high = np.quantile(samples, [.025, .975], axis=0)
    critical = float(np.quantile(np.max(np.abs(samples), axis=1), .95))
    radii = critical*se
    return {'bands': [{'difference': float(estimate[j]), 'pointwise_low_95': float(estimate[j]-high[j]*se[j]),
        'pointwise_high_95': float(estimate[j]-low[j]*se[j]), 'simultaneous_low_95': float(estimate[j]-radii[j]),
        'simultaneous_high_95': float(estimate[j]+radii[j])} for j in range(a.shape[1])],
        'standard_errors': se.tolist(), 'joint_radius_by_contrast': radii.tolist(), 'joint_critical': critical,
        'family_size': a.shape[1], 'observations': len(a), 'repetitions': repeats, 'block_length': block_length,
        'hac_lags': hac_lags, 'seed': seed,
        'method': 'Paired circular-block bootstrap-t with Bartlett HAC Sharpe influence scores; max-absolute studentized family, exploratory',
        'conventions': 'Same ddof=1 descriptive Sharpe; influence delta method scaled by sqrt((n-1)/n). Biased lag covariances use denominator n. HAC re-estimated within each resample. No prewhitening, lag selection, variance floor, discarded draws or claim of universal finite-sample coverage.'}
