"""Causal calendar-lag signals; prefix sums share historical reads across horizons."""
import numpy as np
import pandas as pd

NAMES = ('momentum_12_2', 'seasonal5', 'seasonal20', 'offseason_reversal20',
         'seasonal_gap5', 'seasonal_gap20', 'seasonal_residual20', 'momentum_seasonal_blend')


def _normalize(values):
    values = values - values.mean(axis=-1, keepdims=True)
    gross = np.abs(values).sum(axis=-1, keepdims=True)
    return np.divide(values, gross, out=np.zeros_like(values), where=gross > 1e-12)


def _rank_weights(values):
    # Predeclared score resolution avoids splitting source-precision ties merely
    # because prefix sums and direct sums accumulate floating error differently.
    return _normalize(pd.DataFrame(np.round(values, 12)).rank(axis=1, method='average').to_numpy())


def seasonal_targets(returns):
    """Row t trades month t using at most t-2; twenty-year warmup is fixed."""
    r = np.asarray(returns, dtype=float)
    if r.ndim != 2 or not 264 <= len(r) <= 1200 or not 4 <= r.shape[1] <= 64 or not np.isfinite(r).all() or (r <= -1).any():
        raise ValueError('Need finite monthly total returns > -1, 264..1200 months and 4..64 assets.')
    positions = np.arange(240, len(r))
    prefix = np.vstack((np.zeros(r.shape[1]), r.cumsum(axis=0)))
    log_prefix = np.vstack((np.zeros(r.shape[1]), np.log1p(r).cumsum(axis=0)))
    mom = np.expm1(log_prefix[positions-1] - log_prefix[positions-12])
    seasonal = {}
    for years in (5, 20):
        means = np.empty_like(r)
        means[:] = np.nan
        for phase in range(12):
            seq = r[phase::12]
            cumulative = np.vstack((np.zeros(r.shape[1]), seq.cumsum(axis=0)))
            means[phase+12*np.arange(years, len(seq))] = (cumulative[years:-1] - cumulative[:-years-1])/years
        annual = means[positions]
        other = (prefix[positions-1] - prefix[positions-12*years] - years*annual)/(11*years-1)
        seasonal[years] = (annual, other)
    raw = {'momentum_12_2': mom, 'seasonal5': seasonal[5][0], 'seasonal20': seasonal[20][0],
           'offseason_reversal20': -seasonal[20][1],
           'seasonal_gap5': seasonal[5][0]-seasonal[5][1],
           'seasonal_gap20': seasonal[20][0]-seasonal[20][1]}
    targets = {name: _rank_weights(score) for name, score in raw.items()}
    # Direct centered sample std avoids a difference of raw second moments.
    window = np.lib.stride_tricks.sliding_window_view(r, 12, axis=0)
    vol = window[positions-13].std(axis=-1, ddof=1)
    controls = np.stack((targets['momentum_12_2'], _rank_weights(vol)), axis=-1)
    y = targets['seasonal_gap20']
    coefficients = np.einsum('tij,tj->ti', np.linalg.pinv(controls, rcond=1e-12), y)
    residual = y - np.einsum('tij,tj->ti', controls, coefficients)
    targets['seasonal_residual20'] = _normalize(residual)
    targets['momentum_seasonal_blend'] = _normalize(.5*(targets['momentum_12_2']+targets['seasonal_residual20']))
    return positions, targets
