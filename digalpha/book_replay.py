"""Bounded offline checks of saved monthly ledgers, with explicit evidence limits."""

import numbers

import numpy as np
import pandas as pd

from .statistics import max_stat_bootstrap, paired_sharpe_intervals, simultaneous_mean_bands


BOOK_KINDS = {'beta_construction_study', 'calendar_characteristic_study', 'momentum_path_study'}
PERIOD_FIELDS = ('net_return', 'excess_return', 'risk_free_return', 'market_return', 'turnover',
                 'transaction_cost', 'stock_borrow_cost', 'financing_spread_cost', 'cash_interest',
                 'asset_pnl', 'target_gross', 'target_net', 'ending_nav')
ATTRIBUTION_FIELDS = ('asset_pnl', 'cash_interest', 'risk_free_return', 'transaction_cost',
                      'stock_borrow_cost', 'financing_spread_cost', 'excess_return')
DAILY_ONLY = {'daily_close_max_drawdown', 'maximum_drifting_gross'}


def same(actual, saved, context):
    """Compare full schemas; booleans, nonfinite numbers and missing fields cannot pass."""
    if isinstance(actual, dict):
        if not isinstance(saved, dict) or set(actual) != set(saved):
            raise ValueError('Replay schema mismatch: ' + context)
        for key, value in actual.items():
            same(value, saved[key], context + '/' + str(key))
    elif isinstance(actual, (list, tuple)):
        if not isinstance(saved, (list, tuple)) or len(actual) != len(saved):
            raise ValueError('Replay sequence mismatch: ' + context)
        for i, (a, b) in enumerate(zip(actual, saved)):
            same(a, b, context + '/' + str(i))
    elif isinstance(actual, numbers.Real) and not isinstance(actual, bool):
        if isinstance(saved, bool) or not isinstance(saved, numbers.Real) or not np.isfinite(saved) or not np.isclose(actual, saved, rtol=1e-9, atol=1e-11):
            raise ValueError('Replay numeric mismatch: ' + context)
    elif type(actual) is not type(saved) or actual != saved:
        raise ValueError('Replay value mismatch: ' + context)


def _number(value, context):
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not np.isfinite(value):
        raise ValueError('Replay needs a finite number: ' + context)
    return float(value)


def _date(value):
    if not isinstance(value, str) or len(value) != 10:
        raise ValueError('Replay dates must be ISO calendar dates.')
    result = pd.Timestamp(value)
    if pd.isna(result) or result.tz is not None or str(result.date()) != value:
        raise ValueError('Replay dates must be ISO calendar dates.')
    return result


def _period_arrays(periods, cost_bps, name):
    if not isinstance(periods, list) or not 0 <= len(periods) <= 2400:
        raise ValueError('Replay needs at most 2400 monthly periods per book.')
    dates, arrays = [], {key: [] for key in PERIOD_FIELDS}
    previous_nav = 1.
    for i, period in enumerate(periods):
        if set(period) != set(PERIOD_FIELDS) | {'entry_date', 'exit_date'}:
            raise ValueError('Replay period schema mismatch: ' + name)
        entry, exit_ = _date(period['entry_date']), _date(period['exit_date'])
        if entry >= exit_ or exit_.to_period('M') != entry.to_period('M') + 1 or (dates and entry != dates[-1][1]):
            raise ValueError('Replay monthly calendar is discontinuous: ' + name)
        dates.append((entry, exit_))
        p = {key: _number(period[key], name + '/' + key) for key in PERIOD_FIELDS}
        if any(p[key] < 0 for key in ('turnover', 'transaction_cost', 'stock_borrow_cost', 'financing_spread_cost', 'target_gross')):
            raise ValueError('Replay has negative cost, turnover or gross: ' + name)
        if min(p['net_return'], p['risk_free_return'], p['market_return']) <= -1 or p['ending_nav'] <= 0:
            raise ValueError('Replay completed period has an invalid return or NAV: ' + name)
        if abs(p['target_net']) > p['target_gross'] + 1e-11:
            raise ValueError('Replay net target exceeds gross: ' + name)
        same(p['turnover'] * cost_bps / 10000, p['transaction_cost'], name + '/transaction_fee')
        same(p['net_return'] - p['risk_free_return'], p['excess_return'], name + '/excess_identity')
        same(p['asset_pnl'] + p['cash_interest'] - p['transaction_cost'] - p['stock_borrow_cost'] - p['financing_spread_cost'],
             p['net_return'], name + '/funding_identity')
        same(previous_nav * (1 + p['net_return']), p['ending_nav'], name + '/nav_chain')
        previous_nav = p['ending_nav']
        for key in PERIOD_FIELDS:
            arrays[key].append(p[key])
    return dates, {key: np.asarray(value) for key, value in arrays.items()}


def _monthly_metrics(a):
    """Independent arithmetic from saved monthly cash/return columns."""
    net, excess = a['net_return'], a['excess_return']
    nav = np.r_[1., np.cumprod(1 + net)]
    market = a['market_return'] - a['risk_free_return']
    net_sd, excess_sd = net.std(ddof=1), excess.std(ddof=1)
    centered_market = market - market.mean()
    variance = np.sum(centered_market ** 2) / (len(net) - 1)
    beta = float(np.sum((excess - excess.mean()) * centered_market) / np.sum(centered_market ** 2)) if variance > 1e-15 else None
    return {'periods': len(net), 'annual_return': float(np.expm1(np.log1p(net).mean() * 12)),
            'annual_volatility': float(net_sd * np.sqrt(12)), 'total_return': float(nav[-1] - 1),
            'max_drawdown': float((nav / np.maximum.accumulate(nav) - 1).min()),
            'sharpe_net_zero_rf': float(net.mean() / net_sd * np.sqrt(12)) if net_sd > 1e-12 else None,
            'sharpe_excess': float(excess.mean() / excess_sd * np.sqrt(12)) if excess_sd > 1e-12 else None,
            'realized_market_beta': beta,
            'descriptive_annual_market_alpha': float(12 * (excess.mean() - beta * market.mean())) if beta is not None else None,
            'mean_turnover': float(a['turnover'].mean())}


def _attribution(a):
    return {'observed_periods': len(a['net_return']), **{key: float(12 * a[key].mean()) for key in ATTRIBUTION_FIELDS}} if len(a['net_return']) else None


def verify_book_record(record, *, repeats=499):
    if not isinstance(record, dict) or record.get('kind') not in BOOK_KINDS:
        raise ValueError('Unsupported funded-book study kind.')
    if type(repeats) is not int or not 99 <= repeats <= 4999:
        raise ValueError('Use 99..4999 bootstrap repetitions.')
    books, specs, config = record['books'], record['candidate_definitions'], record['config']
    if not isinstance(books, dict) or not 1 <= len(books) <= 32 or set(books) != set(specs) or type(record['candidate_count']) is not int or record['candidate_count'] != len(books):
        raise ValueError('Incomplete or oversized funded-book family.')
    fees = _number(config['cost_bps'], 'cost_bps')
    if fees < 0:
        raise ValueError('Negative declared transaction cost.')
    for field in ('borrow_bps_annual', 'financing_spread_bps_annual'):
        if _number(config[field], field) < 0:
            raise ValueError('Negative declared funding cost.')
    source_repeats = config['bootstrap_repeats']
    if type(source_repeats) is not int or not 99 <= source_repeats <= 4999:
        raise ValueError('Invalid source bootstrap repetitions.')
    first, last = _date(record['holdout_entry']), _date(record['last_exit'])
    names, arrays, calendars, failures = list(books), {}, {}, []
    verified_fields = 0
    for name, book in books.items():
        dates, a = _period_arrays(book['periods'], fees, name)
        arrays[name], calendars[name] = a, dates
        if dates and dates[0][0] != first:
            raise ValueError('Replay book starts outside declared holdout: ' + name)
        if book['metrics'] is None:
            failure = book['failure']; reason = failure['reason']
            if reason not in {'bankruptcy', 'nonfinite_accounting'} or book['status'] != 'failed_' + reason:
                raise ValueError('Invalid terminal failure category: ' + name)
            same(len(dates), failure['completed_periods_before_failure'], name + '/failure_period_count')
            date = _date(failure['date']); latest = dates[-1][1] if dates else first
            if not latest <= date <= last or latest >= last:
                raise ValueError('Failure date is outside its unfinished holding period: ' + name)
            if date.to_period('M') > latest.to_period('M') + 1:
                raise ValueError('Failure date skips an unrecorded holding period: ' + name)
            terminal = failure['terminal_nav']
            if (reason == 'bankruptcy' and _number(terminal, name + '/terminal_nav') > 0) or (reason == 'nonfinite_accounting' and terminal is not None):
                raise ValueError('Failure NAV contradicts its reason: ' + name)
            if 'paired_sharpe_difference' in book:
                raise ValueError('Failed book must not have a full-horizon Sharpe comparison.')
            failures.append(name)
        else:
            if not 24 <= len(dates) <= 2400 or dates[-1][1] != last:
                raise ValueError('Complete book does not cover the declared holdout: ' + name)
            expected = _monthly_metrics(a)
            same(expected, {k: v for k, v in book['metrics'].items() if k not in DAILY_ONLY}, name + '/monthly_metrics')
            verified_fields += len(expected)
            # These inequalities are sanity bounds, not a reconstruction of daily data.
            daily_dd = _number(book['metrics']['daily_close_max_drawdown'], name + '/daily_dd')
            drift = _number(book['metrics']['maximum_drifting_gross'], name + '/drifting_gross')
            if not -1 < daily_dd <= expected['max_drawdown'] + 1e-11 or drift < a['target_gross'].max() - 1e-11:
                raise ValueError('Daily risk summary contradicts saved monthly bounds: ' + name)
        if 'annualized_mean_attribution' in book:
            same(_attribution(a), book['annualized_mean_attribution'], name + '/attribution')
    same(failures, record['failed_books'], 'failed_books')
    complete = [name for name in names if name not in failures]
    if not complete:
        raise ValueError('This replay requires a complete book to establish the common calendar.')
    calendar, shared = calendars[complete[0]], arrays[complete[0]]
    for name in names:
        same([(str(a.date()), str(b.date())) for a, b in calendars[name]],
             [(str(a.date()), str(b.date())) for a, b in calendar[:len(calendars[name])]], name + '/common_calendar')
        for key in ('market_return', 'risk_free_return'):
            same(arrays[name][key].tolist(), shared[key][:len(calendars[name])].tolist(), name + '/common_' + key)
        if name in failures:
            pending = calendar[len(calendars[name])]
            if not pending[0] <= _date(books[name]['failure']['date']) <= pending[1]:
                raise ValueError('Failure date is outside the first unfinished interval: ' + name)
    reference = record['reference']
    if reference not in books or record['primary_comparison'] not in books:
        raise ValueError('Missing declared baseline or primary comparison.')
    pairs = [(name, reference) for name in names if name != reference]
    is_path = record['kind'] == 'momentum_path_study'
    if is_path:
        protocol = record['study_protocol']
        same(reference, protocol['reference'], 'protocol_reference')
        same(record['primary_comparison'], protocol['primary_comparison'], 'protocol_primary')
        extra = protocol['additional_predeclared_contrast']
        if len(extra) != 2 or any(name not in books for name in extra) or extra[0] == extra[1]:
            raise ValueError('Invalid additional path comparison.')
        pairs.append(tuple(extra))
    eligible = {name for name in complete if books[name]['metrics']['sharpe_excess'] is not None}
    valid = [pair for pair in pairs if set(pair) <= eligible]
    excluded = [list(pair) for pair in pairs if not set(pair) <= eligible]
    band_books = {left for left, right in valid if right == reference}
    if {name for name, b in books.items() if 'paired_sharpe_difference' in b} != band_books:
        raise ValueError('Saved book bands do not match the complete comparison family.')
    if is_path:
        same([list(pair) for pair in valid], [[p['left'], p['right']] for p in record['comparisons']], 'comparison_family')
        same(excluded, record['inference']['excluded_pairs'], 'excluded_pairs')
    elif record['kind'] == 'calendar_characteristic_study' and valid:
        same([name for name in names if name not in eligible], record['inference']['excluded_books'], 'excluded_books')
    inference_checked, sensitivity, positive = 0, {}, []
    if valid:
        x = np.column_stack([arrays[left]['excess_return'] for left, _ in valid])
        y = np.column_stack([arrays[right]['excess_return'] for _, right in valid])
        original = paired_sharpe_intervals(x, y, repeats=source_repeats)
        same({k: v for k, v in original.items() if k != 'bands'},
             {k: v for k, v in record['inference'].items() if k not in {'excluded_pairs', 'excluded_books'}}, 'original_inference')
        for j, ((left, right), band) in enumerate(zip(valid, original['bands'])):
            if is_path:
                same(band, record['comparisons'][j]['paired_sharpe_difference'], left + '/' + right + '/contrast')
            if right == reference:
                same(band, books[left]['paired_sharpe_difference'], left + '/paired_sharpe_difference')
            if band['simultaneous_low_95'] > 0:
                positive.append(left + ' minus ' + right if is_path else left)
        inference_checked = len(valid)
        if record['kind'] == 'beta_construction_study':
            means = simultaneous_mean_bands(x - y, repeats=source_repeats)
            pvalues = max_stat_bootstrap(x - y, repeats=source_repeats)
            for j, (left, _) in enumerate(valid):
                same(means['bands'][j], books[left]['mean_improvement_joint_band'], left + '/mean_joint_band')
                same(pvalues['familywise_p'][j], books[left]['mean_improvement_familywise_p'], left + '/familywise_p')
        for length in (1, 3, 6):
            bands = original if length == 3 and repeats == source_repeats else paired_sharpe_intervals(x, y, repeats=repeats, block_length=length)
            sensitivity[str(length)] = {'joint_radius': bands['joint_radius'],
                'primary_sharpe_difference': next((band for (left, right), band in zip(valid, bands['bands'])
                                                   if left == record['primary_comparison'] and right == reference), None),
                'comparisons': [{'left': left, 'right': right, **band} for (left, right), band in zip(valid, bands['bands'])],
                'positive_joint_comparisons': [left + ' minus ' + right for (left, right), band in zip(valid, bands['bands']) if band['simultaneous_low_95'] > 0]}
    else:
        status = 'no_complete_nondegenerate_pairs' if is_path else 'no_complete_reference_or_comparisons'
        same({'status': status, **({'excluded_pairs': excluded} if is_path else {})}, record['inference'], 'empty_inference')
    same(positive, record['positive_joint_sharpe_comparisons'], 'positive_joint_comparisons')
    ic_summary = {'status': 'no_saved_ic_sequence'}
    ic_key = 'target_weight_rank_ic' if is_path else 'rank_ic'
    if any(ic_key in books[name] for name in names):
        values = []
        for name in names:
            detail = books[name][ic_key]
            if len(detail['period_values']) != len(calendar):
                raise ValueError('Saved IC sequence has the wrong calendar length.')
            seq = [np.nan if value is None else _number(value, name + '/ic') for value in detail['period_values']]
            a = np.asarray(seq); finite = np.isfinite(a)
            if (np.abs(a[finite]) > 1 + 1e-12).any():
                raise ValueError('Saved IC is outside correlation bounds.')
            same(int(finite.sum()), detail['valid_periods'], name + '/ic_count')
            same(float(a[finite].mean()) if finite.any() else None, detail['mean_over_valid_periods'], name + '/ic_mean')
            values.append(a)
        bands = simultaneous_mean_bands(np.column_stack(values), repeats=source_repeats)
        same({k: v for k, v in bands.items() if k != 'bands'}, record['ic_inference'], 'ic_inference')
        for name, band in zip(names, bands['bands']):
            same(band, books[name][ic_key]['joint_band'], name + '/ic_joint_band')
        ic_summary = {'status': 'saved_ic_summary_consistency_only', 'covered_books': [names[i] for i in bands['covered_columns']],
                      'excluded_books': [names[i] for i in bands['excluded_columns']], 'raw_signal_label_correlations_recomputed': False}
    if is_path:
        if set(record['cost_scenarios']) != set(record['study_protocol']['cost_scenarios']):
            raise ValueError('Cost scenario family changed.')
        base = record['cost_scenarios']['base']
        expected_costs = {key: config[key] for key in ('cost_bps', 'borrow_bps_annual', 'financing_spread_bps_annual')}
        same(expected_costs, record['study_protocol']['base_costs'], 'protocol_base_costs')
        same(expected_costs, record['study_protocol']['cost_scenarios']['base'], 'protocol_base_scenario')
        same({name: {'metrics': b['metrics'], 'failure': b.get('failure'), 'annualized_mean_attribution': b['annualized_mean_attribution']} for name, b in books.items()}, base, 'base_cost_snapshot')
    return {'kind': 'offline_book_replay', 'source_run_id': record.get('run_id'), 'source_kind': record['kind'],
            'source_implementation_sha256': record.get('implementation_sha256'), 'status': 'derived_monthly_consistency_passed',
            'books': len(names), 'complete_books': len(complete), 'metric_groups_verified': len(complete), 'failed_books_checked': failures,
            'reference': reference, 'primary_comparison': record['primary_comparison'],
            'monthly_period_rows_checked': sum(len(a['net_return']) for a in arrays.values()),
            'summary_metric_fields_verified': verified_fields, 'paired_comparisons_verified': inference_checked,
            'original_inference_repeats': source_repeats, 'sensitivity_repeats': repeats,
            'network_calls': 0, 'is_new_market_validation': False, 'ic_replay': ic_summary, 'block_sensitivity': sensitivity,
            'not_reconstructed': ['daily_close_max_drawdown', 'maximum_drifting_gross', 'signals_and_target_weights',
                                  'raw_signal_label_rank_ic', 'development_summaries', 'nonbase_cost_scenario_paths', 'terminal_failure_daily_event'],
            'limitations': [
                'Verifies monthly cash/asset accounting, turnover-based transaction fees, NAV continuity, shared market/RF dates and recomputed monthly summaries. It does not rerun the daily trading engine.',
                'Daily drawdown and drifting leverage receive only necessary-bound checks. Exact values, daily borrow/financing integration and failure-event P&L need daily positions and original inputs.',
                'Failure prefixes retain their completed periods and terminal metadata. No full-horizon metrics are fabricated for a failed book.',
                'Original joint intervals are recomputed with their saved repetition count. Fixed 1/3/6-month block sensitivity reuses the same history; no best block is selected.',
                'IC means and joint bands are recomputed from saved IC values, not from omitted cross-sectional signals or labels. Base-cost duplicate summaries are checked; other scenario metrics and development summaries lack paths and are not replayed.',
                'This is internal numerical consistency, not proof of source authenticity, historical availability, factor formula correctness or new market evidence.']}
