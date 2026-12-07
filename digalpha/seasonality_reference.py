"""Independent direct-lag and per-row least-squares reference, kept for audits."""
import numpy as np


def ranks(values):
    values = np.round(values, 12)
    order = np.argsort(values, kind='stable')
    result = np.empty(len(values), dtype=float)
    i = 0
    while i < len(values):
        j = i+1
        while j < len(values) and values[order[j]] == values[order[i]]:
            j += 1
        result[order[i:j]] = (i+j-1)/2 + 1
        i = j
    return result


def unit(values):
    v = values - sum(values)/len(values)
    total = sum(abs(v))
    return v/total if total > 1e-12 else np.zeros_like(v)


def direct_targets(returns):
    r = np.asarray(returns, dtype=float)
    rows = []
    for t in range(240, len(r)):
        mom = np.prod(1+r[t-12:t-1], axis=0)-1
        annual, other = {}, {}
        for years in (5, 20):
            annual[years] = np.mean(r[[t-12*k for k in range(1, years+1)]], axis=0)
            other[years] = np.mean(r[[t-k for k in range(2, 12*years+1) if k % 12]], axis=0)
        scores = {'momentum_12_2': mom, 'seasonal5': annual[5], 'seasonal20': annual[20],
                  'offseason_reversal20': -other[20], 'seasonal_gap5': annual[5]-other[5],
                  'seasonal_gap20': annual[20]-other[20]}
        weights = {name: unit(ranks(value)) for name, value in scores.items()}
        vol = r[t-13:t-1].std(axis=0, ddof=1)
        x = np.column_stack((weights['momentum_12_2'], unit(ranks(vol))))
        y = weights['seasonal_gap20']
        beta = np.linalg.lstsq(x, y, rcond=1e-12)[0]
        weights['seasonal_residual20'] = unit(y-x@beta)
        weights['momentum_seasonal_blend'] = unit((weights['momentum_12_2']+weights['seasonal_residual20'])/2)
        rows.append(weights)
    return np.arange(240, len(r)), {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
