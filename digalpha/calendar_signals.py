"""Calendar-month lottery/volatility hypotheses; no learned return labels."""

import numpy as np
import pandas as pd

from .metrics import average_ranks


FORMULAS = {
    'max1': '-max(daily simple total returns within the completed month)',
    'max5': '-mean(five largest daily simple total returns within the completed month)',
    'total_vol': '-std(daily simple total returns within the completed month, ddof=1)',
    'ivol_ff3': '-std(OLS residuals of daily asset excess return ~ 1 + official FF3 Mkt-RF + SMB + HML, ddof=1)',
    'max5_residual': 'Residual of centered rank(max5) ~ 1 + centered rank(total_vol) + centered rank(prior-month reversal), cross-sectionally',
    'mom_max5_blend': '0.5*centered rank(momentum_12_2) + 0.5*centered rank(max5_residual), same formation month',
    'momentum_12_2': 'month-end total-return price[m-1] / price[m-12] - 1',
}


def calendar_specs():
    output = {}
    for signal in FORMULAS:
        for lag in ((0,) if signal == 'momentum_12_2' else (0, 1)):
            name = signal + '_lag' + str(lag)
            sources = (['french_momentum'] if signal == 'momentum_12_2' else
                       ['columbia_idiov'] if signal in ('ivol_ff3', 'total_vol') else ['nyu_max'])
            if signal == 'mom_max5_blend':
                sources += ['french_momentum']
            output[name] = {'signal': signal, 'formation_lag_months': lag, 'formula': FORMULAS[signal],
                            'source_ids': sources, 'catalog_id': 'calendar_' + signal,
                            'minimum_daily_returns': 15, 'minimum_cross_section': 10,
                            'portfolio': 'centered signal ranks normalized to gross 1, net 0; no beta/size neutrality',
                            'fidelity': 'Industry research proxy; explicit project missing-data, execution and rank-weight conventions differ from the stock papers.'}
    return output


def centered_ranks(values):
    values = np.asarray(values, dtype=float)
    result = np.full(values.shape, np.nan)
    valid = np.isfinite(values)
    if valid.any():
        result[valid] = (average_ranks(values[valid]) - (valid.sum() + 1) / 2) / valid.sum()
    return result


def residual_scores(response, controls):
    """Same-date ranks, never future-return fitting; singular designs stay missing."""
    x = np.column_stack([np.ones(len(response)), *[centered_ranks(v) for v in controls]])
    y = centered_ranks(response)
    valid = np.isfinite(y) & np.isfinite(x).all(axis=1)
    result = np.full(len(y), np.nan)
    if valid.sum() >= 10:
        coef, _, rank, _ = np.linalg.lstsq(x[valid], y[valid], rcond=None)
        if rank == x.shape[1]:
            residual = y[valid] - x[valid] @ coef
            # Numerical noise from an exact fit must not become spurious ranks.
            result[valid] = 0 if np.max(np.abs(residual)) < 1e-12 else residual
    return result


def _residual_volatility(returns, daily_factors, eligible):
    """Batch independent OLS responses that share their finite-observation mask."""
    x = np.column_stack([np.ones(len(returns)), daily_factors[:, :3]])
    y = returns - daily_factors[:, 3, None]
    result = np.full(returns.shape[1], np.nan)
    groups = {}
    for j in np.flatnonzero(eligible):
        mask = np.isfinite(y[:, j])
        groups.setdefault(mask.tobytes(), (mask, []))[1].append(j)
    for mask, columns in groups.values():
        observed = y[np.ix_(mask, columns)]
        coef, _, rank, _ = np.linalg.lstsq(x[mask], observed, rcond=None)
        if rank == x.shape[1]:
            volatility = (observed - x[mask] @ coef).std(axis=0, ddof=1)
            result[columns] = -np.where(volatility < 1e-12, 0, volatility)
    return result


def calendar_signals(panel, factors):
    """Only months followed by an observed next-month session are returned.

    Skip the initial source month, whose first return was rebased away. Interior
    missing prices create missing returns, never multi-day bridged observations.
    Batched least squares shares one design solve per month/missingness pattern.
    """
    panel.validate()
    if panel.close.size > 2_000_000:
        raise ValueError('Calendar study exceeds two million price cells.')
    if tuple(factors.columns) != ('Mkt-RF', 'SMB', 'HML', 'RF') or not factors.index.equals(panel.close.index):
        raise ValueError('Exact aligned official FF3 daily columns are required; FF5 SMB is not substituted.')
    if not np.isfinite(factors.to_numpy()).all() or (factors['RF'] <= -1).any():
        raise ValueError('Daily factors must be finite with valid RF.')
    month_keys = panel.close.index.to_period('M')
    starts = np.flatnonzero(np.r_[True, month_keys[1:] != month_keys[:-1]])
    months = month_keys[starts]
    if not months.equals(pd.period_range(months[0], months[-1], freq='M')):
        raise ValueError('Source calendar has a missing month.')
    ends = np.r_[starts[1:] - 1, len(month_keys) - 1]
    n, a = len(months), len(panel.close.columns)
    arrays = {name: np.full((n, a), np.nan) for name in FORMULAS}
    counts = np.zeros((n, a), dtype=int)
    reversal = np.full((n, a), np.nan)
    returns = panel.returns.to_numpy()
    daily = factors.to_numpy()
    prices = panel.close.to_numpy()[ends]
    # Last source month is never presumed complete, including a mid-month end.
    for m in range(1, n - 1):
        start, stop = starts[m], ends[m] + 1
        r = returns[start:stop]
        counts[m] = np.isfinite(r).sum(axis=0)
        eligible = panel.eligible.iloc[ends[m]].to_numpy() & (counts[m] >= 15)
        for j in np.flatnonzero(eligible):
            finite = r[np.isfinite(r[:, j]), j]
            arrays['max1'][m, j] = -finite.max()
            arrays['max5'][m, j] = -np.partition(finite, len(finite) - 5)[-5:].mean()
            arrays['total_vol'][m, j] = -finite.std(ddof=1)
            if counts[m, j] == len(r):
                reversal[m, j] = -(np.prod(1 + finite) - 1)
        arrays['ivol_ff3'][m] = _residual_volatility(r, daily[start:stop], eligible)
        if m >= 12:
            arrays['momentum_12_2'][m] = prices[m - 1] / prices[m - 12] - 1
            arrays['momentum_12_2'][m, ~panel.eligible.iloc[ends[m]].to_numpy()] = np.nan
        arrays['max5_residual'][m] = residual_scores(arrays['max5'][m], [arrays['total_vol'][m], reversal[m]])
        arrays['mom_max5_blend'][m] = 0.5 * centered_ranks(arrays['momentum_12_2'][m]) + 0.5 * centered_ranks(arrays['max5_residual'][m])
    output = {name: pd.DataFrame(values[1:-1], index=months[1:-1], columns=panel.close.columns) for name, values in arrays.items()}
    return output, {'minimum_daily_returns': 15, 'residual_ddof': 1, 'first_month_skipped': str(months[0]),
                    'last_unconfirmed_month_skipped': str(months[-1]),
                    'missing_signal_cells': {name: int(frame.isna().sum().sum()) for name, frame in output.items()},
                    'monthly_regression': 'One matrix least-squares solve per month and shared observation mask; intercept plus FF3.'}


def rank_weights(score):
    ranks = centered_ranks(score)
    if np.isfinite(ranks).sum() < 10:
        raise ValueError('Fewer than 10 available formation-time signals; no silent universe reduction.')
    weights = np.nan_to_num(ranks)
    gross = np.abs(weights).sum()
    return weights / gross if gross > 1e-12 else np.zeros(len(weights))
