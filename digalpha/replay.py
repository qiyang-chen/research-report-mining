"""Offline verification of bounded derived study traces, without market downloads."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .statistics import paired_sharpe_intervals
from .volatility import excess_metrics, overlay_return_series
from .book_replay import BOOK_KINDS, verify_book_record
from .crash_replay import verify_crash_record
from .momentum_replay import verify_momentum_extension
from .mixture_replay import verify_factor_mixture
from .size_momentum_replay import verify_size_momentum
from .size_hedge_replay import verify_size_hedge
from .hedge_controls_replay import verify_hedge_controls
from .sharpe_calibration_replay import verify_sharpe_calibration
from .inference_comparison_replay import verify_inference_comparison
from .study_inference_replay import verify_study_inference
from .seasonality_replay import verify_seasonality
from .integrity import read_bounded_json


def _assert_metrics(actual, expected, context):
    if set(actual) != set(expected):
        raise ValueError(f"Metric schema changed or is incomplete: {context}")
    for key, value in actual.items():
        old = expected[key]
        if value is None or old is None:
            if value is not old:
                raise ValueError(f"Metric mismatch: {context}/{key}")
        elif not np.isfinite(old) or not np.isclose(value, old, rtol=1e-9, atol=1e-11):
            raise ValueError(f"Metric mismatch: {context}/{key}")


def verify_volatility_record(record, *, repeats=499):
    """Cross-check all variants against a common implied reference return stream.

    This checks internal consistency, not provenance, source authenticity or
    original training calculations. It cannot certify a report against forgery.
    """
    if not isinstance(record, dict) or record.get('kind') != 'volatility_managed_factor_study':
        raise ValueError("This replay currently supports volatility-study reports only.")
    if not isinstance(repeats, int) or not 99 <= repeats <= 4999:
        raise ValueError("Use 99..4999 bootstrap repetitions.")
    definitions = record['candidate_definitions']
    trace, config = record['holdout_trace'], record['config']
    if not 1 <= len(definitions) <= 64 or set(definitions) != set(record['comparisons']):
        raise ValueError("Incomplete or oversized study family.")
    dates = pd.PeriodIndex(trace['months'], freq='M')
    if not 24 <= len(dates) <= 2400 or not dates.equals(pd.period_range(dates[0], dates[-1], freq='M')):
        raise ValueError("Invalid monthly replay calendar.")
    for key in ('adjusted_factor_returns', 'multipliers'):
        if set(trace[key]) != set(definitions):
            raise ValueError("Incomplete derived trace.")
    base_by_factor, arrays = {}, {}
    metrics_checked = 0
    for name, spec in definitions.items():
        adjusted = np.asarray(trace['adjusted_factor_returns'][name], dtype=float)
        weights = np.asarray(trace['multipliers'][name], dtype=float)
        if adjusted.shape != (len(dates),) or weights.shape != adjusted.shape or not np.isfinite(adjusted).all() or not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("Invalid or nonpositive derived trace multiplier.")
        cap = spec['cap']
        if cap is not None and (weights > cap + 1e-12).any():
            raise ValueError("Derived trace violates its declared cap.")
        _, fee_only, _, _ = overlay_return_series(np.zeros(len(dates)), weights, config['overlay_cost_bps'], config['financing_spread_bps_annual'])
        implied_base = (adjusted - fee_only) / weights
        factor = spec['factor']
        if factor in base_by_factor:
            if not np.allclose(implied_base, base_by_factor[factor], rtol=1e-9, atol=1e-11):
                raise ValueError("Variant traces imply inconsistent reference returns.")
        else:
            base_by_factor[factor] = implied_base
        detail = record['comparisons'][name]
        gross, restored, changes, finance = overlay_return_series(implied_base, weights, config['overlay_cost_bps'], config['financing_spread_bps_annual'])
        for key, values in (('holdout_gross', gross), ('holdout_cost_proxy_adjusted', restored)):
            _assert_metrics(excess_metrics(values), detail[key], name + '/' + key)
            metrics_checked += 1
        for key, value in (('mean_multiplier', weights.mean()), ('max_multiplier', weights.max()),
                           ('mean_absolute_multiplier_change', changes.mean()), ('mean_monthly_financing_proxy', finance.mean())):
            if not np.isclose(value, detail[key], rtol=1e-9, atol=1e-11):
                raise ValueError("Multiplier summary mismatch: " + name + '/' + key)
        for cost, expected in detail['cost_sensitivity_bps'].items():
            adjusted_at_cost = overlay_return_series(implied_base, weights, float(cost), config['financing_spread_bps_annual'])[1]
            _assert_metrics(excess_metrics(adjusted_at_cost), expected, name + '/cost_' + cost)
            metrics_checked += 1
        arrays[name] = adjusted
    baseline = {}
    if set(base_by_factor) != set(record['reference']):
        raise ValueError("Incomplete reference factor summaries.")
    for factor, values in base_by_factor.items():
        baseline[factor] = overlay_return_series(values, np.ones(len(dates)), config['overlay_cost_bps'], config['financing_spread_bps_annual'])[1]
        for key, series in (('gross', values), ('cost_proxy_adjusted', baseline[factor])):
            _assert_metrics(excess_metrics(series), record['reference'][factor][key], factor + '/' + key)
            metrics_checked += 1
    names = list(definitions)
    managed = np.column_stack([arrays[name] for name in names])
    reference = np.column_stack([baseline[definitions[name]['factor']] for name in names])
    sensitivity = {}
    for length in (1, 3, 6):
        inference = paired_sharpe_intervals(managed, reference, repeats=repeats, block_length=length)
        for name, band in zip(names, inference['bands']):
            original = record['comparisons'][name]['paired_sharpe_difference']['difference']
            if not np.isclose(band['difference'], original, rtol=1e-9, atol=1e-11):
                raise ValueError("Reported paired Sharpe difference is inconsistent.")
        primary = names.index(record['primary_comparison'])
        sensitivity[str(length)] = {'joint_radius': inference['joint_radius'],
                                   'primary_sharpe_difference': inference['bands'][primary],
                                   'positive_joint_comparisons': [name for name, band in zip(names, inference['bands'])
                                                                 if band['simultaneous_low_95'] > 0]}
    return {'kind': 'offline_study_replay', 'source_run_id': record.get('run_id'),
            'source_implementation_sha256': record.get('implementation_sha256'),
            'months': len(dates), 'candidates': len(names), 'metric_groups_verified': metrics_checked,
            'status': 'derived_trace_consistency_passed', 'network_calls': 0,
            'is_new_market_validation': False, 'bootstrap_repeats': repeats, 'block_sensitivity': sensitivity,
            'limitations': ['Recomputes saved derived research traces without downloading source returns.',
                            'Reconstructs implied base factor returns only in memory to cross-check different variants; no reconstructed raw file is written.',
                            'Checks internal numerical consistency only; source authenticity, input point-in-time correctness and training normalization require the original inputs.',
                            'Changing bootstrap block length reanalyzes the same observed history and supplies no fresh holdout evidence.']}


def replay_report(path, *, repeats=499):
    path = Path(path)
    try:
        record, payload = read_bounded_json(path)
        if isinstance(record, dict) and record.get('kind') in BOOK_KINDS:
            result = verify_book_record(record, repeats=repeats)
        elif isinstance(record, dict) and record.get('kind') == 'industry_seasonality_study':
            result = verify_seasonality(record)
        elif isinstance(record, dict) and record.get('kind') == 'study_inference_sensitivity_audit':
            result = verify_study_inference(record, path.parent)
        elif isinstance(record, dict) and record.get('kind') == 'sharpe_inference_comparison':
            result = verify_inference_comparison(record, path.parent)
        elif isinstance(record, dict) and record.get('kind') == 'sharpe_interval_calibration':
            result = verify_sharpe_calibration(record, path.parent)
        elif isinstance(record, dict) and record.get('kind') == 'hedge_static_control_study':
            result = verify_hedge_controls(record, path.parent)
        elif isinstance(record, dict) and record.get('kind') == 'size_momentum_hedge_study':
            result = verify_size_hedge(record, path.parent)
        elif isinstance(record, dict) and record.get('kind') == 'size_momentum_study':
            result = verify_size_momentum(record)
        elif isinstance(record, dict) and record.get('kind') == 'factor_mixture_study':
            result = verify_factor_mixture(record)
        elif isinstance(record, dict) and record.get('kind') == 'monthly_momentum_extension':
            result = verify_momentum_extension(record)
        elif isinstance(record, dict) and record.get('kind') == 'momentum_crash_study':
            result = verify_crash_record(record)
        elif isinstance(record, dict) and record.get('kind') == 'volatility_managed_factor_study':
            result = verify_volatility_record(record, repeats=repeats)
        else:
            raise ValueError('Replay supports volatility, beta, calendar, path, momentum-crash/monthly-risk, factor-mixture and size-momentum studies with saved traces; early studies may lack required inputs.')
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("Incomplete or malformed study report.") from exc
    result['source_report_sha256'] = hashlib.sha256(payload).hexdigest()
    return result
