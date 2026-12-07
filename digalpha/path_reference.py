"""Frozen 0.8/0.9 path calculator for explicit numerical/performance comparisons only.

Only explicit benchmarks and revision checks call this reference. It retains float
summation of per-day IDMAG coefficients and the old int64 prefix allocation.
"""

import numpy as np
import pandas as pd

from .metrics import average_ranks


def scalar_reference_path_measures(panel):
    """Use cumulative counts for overlapping annual windows; never bridge gaps."""
    panel.validate()
    if panel.close.size > 2_000_000:
        raise ValueError('Path study exceeds the two-million-cell panel budget.')
    keys = panel.close.index.to_period('M')
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    months = keys[starts]
    if not months.equals(pd.period_range(months[0], months[-1], freq='M')):
        raise ValueError('Path formation calendar has a missing month.')
    if len(months) < 16:
        raise ValueError('Need complete annual formation history, a skipped month and a following session.')
    ends = np.r_[starts[1:] - 1, len(keys) - 1]
    returns = panel.returns.to_numpy()
    finite = np.isfinite(returns)
    prefixes = [np.vstack([np.zeros((1, returns.shape[1]), dtype=np.int64), np.cumsum(mask, axis=0)])
                for mask in (finite, returns > 0, returns < 0)]
    names = ('pret12', 'pret11', 'id', 'idz', 'idmag')
    output = {name: np.full((len(months) - 14, returns.shape[1]), np.nan) for name in names}
    coverage = []
    price = panel.close.to_numpy()
    for row, m in enumerate(range(13, len(months) - 1)):
        first, stop = starts[m - 12], ends[m - 1] + 1
        count, positive, negative = [prefix[stop] - prefix[first] for prefix in prefixes]
        pret12 = price[ends[m - 1]] / price[ends[m - 13]] - 1
        pret11 = price[ends[m - 1]] / price[ends[m - 12]] - 1
        valid = (count >= 200) & (count >= 0.9 * (stop - first)) & np.isfinite(pret12) & np.isfinite(pret11)
        valid &= panel.eligible.iloc[ends[m]].to_numpy()
        direction = np.sign(pret12)
        output['pret12'][row, valid] = pret12[valid]
        output['pret11'][row, valid] = pret11[valid]
        output['id'][row, valid] = direction[valid] * (negative[valid] - positive[valid]) / count[valid]
        nonzero = valid & ((positive + negative) > 0)
        output['idz'][row, nonzero] = direction[nonzero] * (negative[nonzero] - positive[nonzero]) / (positive[nonzero] + negative[nonzero])
        for j in np.flatnonzero(valid):
            observed = returns[first:stop, j][finite[first:stop, j]]
            quantile = np.minimum(4, np.floor(5 * (average_ranks(np.abs(observed)) - 0.5) / len(observed))).astype(int)
            # Literal printed equation (2) coefficients; no extra rescaling.
            output['idmag'][row, j] = -direction[j] * np.mean(np.sign(observed) * (5 - quantile) / 15)
        coverage.append({'formation_month': str(months[m]), 'history_first_month': str(months[m - 12]),
                         'history_last_month': str(months[m - 1]), 'expected_daily_returns': int(stop - first),
                         'eligible_by_coverage': int(valid.sum()), 'minimum_observed_returns': int(count.min())})
    frames = {name: pd.DataFrame(values, index=months[13:-1], columns=panel.close.columns) for name, values in output.items()}
    return frames, {'daily_count_method': 'Prefix counts over calendar endpoints; magnitude ranks within each formation window.',
                    'first_formation_month': str(months[13]), 'last_formation_month': str(months[-2]),
                    'coverage': coverage,
                    'missing_cells': {name: int(frame.isna().sum().sum()) for name, frame in frames.items()}}
