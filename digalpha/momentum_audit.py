"""Bounded daily/monthly published-leg reconciliation, with conservative rounding bounds."""

import hashlib

import numpy as np

from .crash_data import DM_URL, GROUPS, parse_momentum_archive
from .network import request_bytes


def reconcile_legs(daily, monthly, precision_unit=1e-5):
    if not np.isfinite(precision_unit) or not 0 < precision_unit < .01:
        raise ValueError('Expected a small positive decimal precision unit.')
    if (tuple(daily.columns) != tuple(monthly.columns) or daily.index.has_duplicates
            or not daily.index.is_monotonic_increasing or not np.isfinite(daily.to_numpy()).all()
            or not np.isfinite(monthly.to_numpy()).all() or (daily <= -1).any().any()):
        raise ValueError('Complete ordered daily/monthly leg returns are required.')
    months = daily.index.to_period('M')
    compound = (1 + daily).groupby(months).prod() - 1
    if not compound.index.equals(monthly.index):
        raise ValueError('Daily/monthly calendars disagree.')
    # One FULL decimal unit bounds both rounding and truncation in either direction.
    low = (1 + daily - precision_unit).clip(lower=0).groupby(months).prod() - 1
    high = (1 + daily + precision_unit).groupby(months).prod() - 1
    gaps = np.maximum(np.maximum(low - monthly - precision_unit, monthly - precision_unit - high), 0)
    error = compound - monthly
    top = gaps.stack().nlargest(12)
    return {'leg_months': int(error.size), 'precision_unit': precision_unit,
            'bound_assumption': 'Each reported daily and monthly leg is within one full final decimal unit of its unrounded value; accommodates nearest rounding and truncation.',
            'max_absolute_difference': float(error.abs().to_numpy().max()),
            'median_absolute_difference': float(np.median(abs(error.to_numpy()))),
            'leg_months_beyond_conservative_precision_bounds': int((gaps > 1e-12).to_numpy().sum()),
            'max_gap_beyond_precision_bounds': float(gaps.to_numpy().max()),
            'largest_disagreements': [{'month': str(index[0]), 'leg': index[1],
                'daily_compound_minus_monthly': float(error.loc[index]), 'minimum_gap_after_precision_allowance': float(value)}
                for index, value in top.items()],
            'interpretation': 'An excess gap rules out declared decimal precision as the sole cause; it does not identify the source of the disagreement or authorize a repair.'}


def audit_author_momentum(*, ca_bundle=None):
    payload = request_bytes(DM_URL, max_bytes=20 * 1024**2, ca_bundle=ca_bundle)
    frames, sizes = parse_momentum_archive(payload)
    return {'kind': 'author_momentum_reconciliation', 'source_url': DM_URL,
            'sha256': hashlib.sha256(payload).hexdigest(), 'download_bytes': len(payload),
            'archive_member_bytes': sizes, 'raw_data_retained': False,
            'groups': {group: reconcile_legs(frames[group, 'd'], frames[group, 'm']) for group in GROUPS},
            'limitations': ['No statement that the daily and monthly portfolios are economically identical.',
                'The author documentation says membership changes only at month ends; the observed discrepancy is retained as unresolved source evidence.',
                'This audit does not rerun or revise previous experiments and is not new return-predictability evidence.']}
