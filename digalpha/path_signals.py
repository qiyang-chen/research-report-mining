"""Formation-path measures from U.S. FIP research; conditional portfolio proxies."""

import numpy as np
import pandas as pd

from .calendar_signals import rank_weights
from .metrics import average_ranks


PATH_RULES = {
    'momentum_12m_tercile': ('pret12', 'equal'),
    'momentum_12m_rank': ('pret12', 'rank'),
    'momentum_11m_rank': ('pret11', 'rank'),
    'fip_continuous_half': ('id', 'continuous_half'),
    'fip_discrete_half': ('id', 'discrete_half'),
    'fip_id_tilt': ('id', 'tilt'),
    'fip_idz_tilt': ('idz', 'tilt'),
    'fip_idmag_tilt': ('idmag', 'tilt'),
}


def path_specs():
    formulas = {
        'pret12': 'P[end(m-1)]/P[end(m-13)]-1: twelve complete months, skipping formation month m',
        'pret11': 'P[end(m-1)]/P[end(m-12)]-1: existing eleven-month momentum control',
        'id': 'sign(PRET12)*(N_negative-N_positive)/N_valid; zero-return days remain in N_valid',
        'idz': 'sign(PRET12)*(N_negative-N_positive)/(N_negative+N_positive); all-zero denominator is missing',
        'idmag': '-sign(PRET12)*sum_integer(sign(daily_return)*(5-absolute_return_quintile_index))/(15*N_valid); quintile index 0..4 from midpoint average ranks; divide once to preserve exact score ties',
    }
    descriptions = {
        'equal': 'Equal weight within bottom/top PRET12 terciles; short/long each 0.5.',
        'rank': 'Centered cross-sectional momentum ranks, net0/gross1.',
        'continuous_half': 'Within each PRET12 tail tercile retain ID at or below its within-leg midpoint-rank median, equal weight each leg.',
        'discrete_half': 'Within each PRET12 tail tercile retain ID at or above its within-leg midpoint-rank median, equal weight each leg.',
        'tilt': 'Within each PRET12 tail tercile weight proportionally to average_rank(-measure); each leg normalized to 0.5.',
    }
    return {name: {'measure': measure, 'construction': construction, 'formula': formulas[measure],
                   'portfolio_formula': descriptions[construction], 'conditioning_return': formulas['pret12'],
                   'source_ids': ['us_fip'] + (['french_momentum'] if name == 'momentum_11m_rank' else []),
                   'catalog_id': 'path_' + ('momentum_control' if construction in ('equal', 'rank') else measure),
                   'minimum_observations': 200, 'minimum_formation_coverage': 0.9,
                   'common_eligibility': 'Every book uses all five finite measures plus signal-date eligibility; no future eligibility.',
                   'fidelity': 'Independent industry adaptation: monthly execution/holding, terciles and within-leg half/tilt replace the stock paper quintiles and six-month holding portfolios.'}
            for name, (measure, construction) in PATH_RULES.items()}


def magnitude_id(window, direction):
    """Column-batched ranks and an exact integer numerator, independent of row order."""
    values, direction = np.asarray(window, dtype=float), np.asarray(direction, dtype=float)
    if values.ndim != 2 or direction.shape != (values.shape[1],) or np.isinf(values).any() or not np.isin(direction, [-1., 0., 1.]).all():
        raise ValueError('IDMAG needs a finite-or-missing return matrix and aligned {-1,0,1} directions.')
    if values.size > 2_000_000:
        raise ValueError('IDMAG window exceeds the two-million-cell budget.')
    finite = np.isfinite(values)
    count = finite.sum(axis=0)
    ranks = pd.DataFrame(np.abs(values)).rank(axis=0, method='average', na_option='keep').to_numpy()
    # Twice an average rank is integral; use integer division for quintile edges.
    twice_rank = np.where(finite, 2 * ranks, 1).astype(np.int64)
    quintile = np.minimum(4, (5 * (twice_rank - 1)) // (2 * np.maximum(count, 1)))
    signs = np.sign(np.where(finite, values, 0)).astype(np.int64)
    numerator = (signs * (5 - quintile)).sum(axis=0, dtype=np.int64)
    result = np.full(values.shape[1], np.nan)
    np.divide(-direction * numerator, 15 * count, out=result, where=count > 0)
    return result


def path_measures(panel):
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
    prefixes = []
    # The 2M-cell budget makes the maximum count safely smaller than int32 max.
    for mask in (finite, returns > 0, returns < 0):
        prefix = np.empty((len(returns) + 1, returns.shape[1]), dtype=np.int32)
        prefix[0] = 0
        np.cumsum(mask, axis=0, dtype=np.int32, out=prefix[1:])
        prefixes.append(prefix)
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
        if valid.any():
            output['idmag'][row, valid] = magnitude_id(returns[first:stop, valid], direction[valid])
        coverage.append({'formation_month': str(months[m]), 'history_first_month': str(months[m - 12]),
                         'history_last_month': str(months[m - 1]), 'expected_daily_returns': int(stop - first),
                         'eligible_by_coverage': int(valid.sum()), 'minimum_observed_returns': int(count.min())})
    frames = {name: pd.DataFrame(values, index=months[13:-1], columns=panel.close.columns) for name, values in output.items()}
    return frames, {'daily_count_method': 'In-place int32 prefix counts over calendar endpoints; batched magnitude ranks within each formation window.',
                    'idmag_arithmetic': 'Exact signed integer numerator divided once by 15*N; theoretical score ties are preserved without rounding input returns.',
                    'first_formation_month': str(months[13]), 'last_formation_month': str(months[-2]),
                    'coverage': coverage,
                    'missing_cells': {name: int(frame.isna().sum().sum()) for name, frame in frames.items()}}


def conditional_weights(pret, measure, construction, eligible):
    """Same contemporaneous universe and deterministic tie handling for all books."""
    pret, measure, eligible = np.asarray(pret), np.asarray(measure), np.asarray(eligible, dtype=bool)
    if pret.ndim != 1 or measure.shape != pret.shape or eligible.shape != pret.shape:
        raise ValueError('Path construction requires aligned vectors.')
    valid = eligible & np.isfinite(pret) & np.isfinite(measure)
    if valid.sum() < 10:
        raise ValueError('Need at least ten complete formation-time path measures.')
    if construction == 'rank':
        return rank_weights(np.where(valid, pret, np.nan))
    if construction not in {'equal', 'continuous_half', 'discrete_half', 'tilt'}:
        raise ValueError('Unknown fixed path portfolio rule.')
    midpoint = np.full(len(pret), np.nan)
    midpoint[valid] = (average_ranks(pret[valid]) - 0.5) / valid.sum()
    weights = np.zeros(len(pret))
    for leg, sign in ((valid & (midpoint <= 1 / 3), -1), (valid & (midpoint >= 2 / 3), 1)):
        indices = np.flatnonzero(leg)
        if len(indices) < 2:
            return np.zeros(len(pret))  # No invented ordering when momentum is flat.
        values = measure[indices]
        if construction in {'continuous_half', 'discrete_half'}:
            q = (average_ranks(values) - 0.5) / len(values)
            keep = q <= 0.5 if construction == 'continuous_half' else q >= 0.5
            indices = indices[keep]
            if len(indices) < 2:
                return np.zeros(len(pret))
            allocation = np.ones(len(indices))
        elif construction == 'tilt':
            allocation = average_ranks(-values)
        else:
            allocation = np.ones(len(indices))
        weights[indices] = sign * 0.5 * allocation / allocation.sum()
    return weights
