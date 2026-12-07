"""Bounded source checks for incompatible Qlib price bases; never repair prices."""
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import zipfile

import numpy as np

PROTOCOL = 'cn_price_integrity_v1'
RETURN_ATOL = 1e-5  # float32 close ratios versus float32 provider returns
FACTOR_RTOL = 1e-4
EXAMPLE_LIMIT = 30


def transition_findings(close, factor, change):
    """Check adjacent calendar observations, never compress gaps or clip returns.

    `change[t]` is tested as close[t]/close[t-1]-1. A mismatch means that
    this interpretation is unverified, not proof that the provider is wrong.
    Findings are source validation, not a signal available at that day's open.
    """
    close, factor, change = [np.asarray(a, dtype=float) for a in (close, factor, change)]
    if close.ndim != 1 or any(a.shape != close.shape for a in (factor, change)):
        raise ValueError('Price integrity arrays must share one chronological axis.')
    adjacent = np.isfinite(close[:-1]) & np.isfinite(close[1:]) & (close[:-1] > 0) & (close[1:] > 0)
    implied = np.full(len(close)-1, np.nan)
    np.divide(close[1:], close[:-1], out=implied, where=adjacent)
    implied -= 1
    factors = np.isfinite(factor[:-1]) & np.isfinite(factor[1:]) & (factor[:-1] > 0) & (factor[1:] > 0)
    ratio = np.full(len(implied), np.nan)
    np.divide(factor[1:], factor[:-1], out=ratio, where=factors)
    reported = np.isfinite(change[1:])
    reset = adjacent & factors & ~reported & (np.abs(close[1:]-1) <= 2e-6) & (np.abs(ratio-1) > FACTOR_RTOL)
    mismatch = adjacent & reported & (np.abs(implied-change[1:]) > RETURN_ATOL)
    unknown = adjacent & (~reported | ~factors) & ~reset
    masks = {'normalization_reset_signature': reset, 'reported_return_inconsistent_with_close_ratio': mismatch,
             'unverified_price_transition': unknown}
    findings = []
    for reason, mask in masks.items():
        for k in np.flatnonzero(mask):
            def finite(value):
                return float(value) if np.isfinite(value) else None
            findings.append({'index': int(k+1), 'reason': reason, 'previous_close': float(close[k]),
                             'close': float(close[k+1]), 'implied_return': float(implied[k]),
                             'reported_change': finite(change[k+1]), 'previous_factor': finite(factor[k]),
                             'factor': finite(factor[k+1])})
    findings.sort(key=lambda row: (row['index'], row['reason']))
    return findings, {'adjacent_priced_pairs': int(adjacent.sum()),
                      'reported_return_comparisons': int((adjacent & reported).sum())}


def audit_china_prices(qlib_zip, context_root, universe='csi500'):
    from .china_data import _ordinary, _metadata, _aligned_calendar, monthly_schedule, _series, file_digest
    path = _ordinary(qlib_zip, 512*1024**2)
    before = path.stat()
    reasons, dates = Counter(), Counter()
    examples, missing_close, missing_metadata, unchecked = [], [], [], []
    issue_symbols = set()
    digest = hashlib.sha256()
    total = read_bytes = pairs = comparisons = 0
    with zipfile.ZipFile(path) as archive:
        original, intervals = _metadata(archive, universe)
        calendar, calendar_audit = _aligned_calendar(original, context_root)
        schedule = monthly_schedule(calendar, intervals)
        first, last = schedule[0][0]-20, schedule[-1][2]
        positions = calendar.get_indexer(original)
        for symbol in sorted(intervals):
            data = {}
            for field in ('close', 'factor', 'change'):
                try:
                    values, size = _series(archive, symbol, field, len(original))
                except KeyError:
                    if field == 'close':
                        missing_close.append(symbol)
                        break
                    missing_metadata.append({'symbol': symbol, 'field': field})
                    values, size = np.full(len(original), np.nan), 0
                read_bytes += size
                if read_bytes > 256*1024**2:
                    raise ValueError('Price integrity scan exceeds 256 MiB uncompressed.')
                aligned = np.full(len(calendar), np.nan)
                aligned[positions] = values
                data[field] = aligned[first:last+1]
            if 'change' not in data:
                continue
            findings, coverage = transition_findings(data['close'], data['factor'], data['change'])
            pairs += coverage['adjacent_priced_pairs']
            comparisons += coverage['reported_return_comparisons']
            if np.isfinite(data['close']).any() and not coverage['reported_return_comparisons']:
                unchecked.append(symbol)
            for row in findings:
                row = dict(row)
                row['date'] = str(calendar[first+row.pop('index')].date())
                row['symbol'] = symbol
                total += 1
                reasons[row['reason']] += 1
                dates[row['date']] += 1
                issue_symbols.add(symbol)
                digest.update(json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()+b'\n')
                if sum(e['reason']==row['reason'] for e in examples) < EXAMPLE_LIMIT//3:
                    examples.append(row)
    archive_digest = file_digest(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('Source archive changed during price integrity audit.')
    blocked = bool(total or missing_metadata or unchecked or not comparisons)
    return {'kind': 'china_price_integrity_audit', 'protocol': PROTOCOL, 'universe': universe,
            'status': 'blocked' if blocked else 'no_detected_conflicts',
            'archive': {'file': path.name, 'bytes': before.st_size, 'sha256': archive_digest},
            'scope': {'first': str(calendar[first].date()), 'last': str(calendar[last].date()),
                      'signal_first': str(calendar[schedule[0][0]].date()), 'includes_lookback_and_final_exit': True},
            'tolerances': {'return_absolute': RETURN_ATOL, 'factor_relative': FACTOR_RTOL, 'unit_close_absolute': 2e-6},
            'coverage': {'historical_symbols': len(intervals), 'adjacent_priced_pairs': pairs,
                         'reported_return_comparisons': comparisons, 'missing_close_symbols': missing_close,
                         'missing_metadata': missing_metadata, 'symbols_without_return_comparisons': unchecked},
            'issue_count': total, 'issue_symbol_count': len(issue_symbols), 'reason_counts': dict(sorted(reasons.items())),
            'first_issue_date': min(dates) if dates else None, 'last_issue_date': max(dates) if dates else None,
            'top_issue_dates': [{'date': d, 'count': n} for d, n in sorted(dates.items(), key=lambda x: (-x[1], x[0]))[:30]],
            'examples': examples, 'examples_truncated': total > len(examples), 'findings_sha256': digest.hexdigest(),
            'feature_bytes_read': read_bytes, 'calendar_alignment': calendar_audit,
            'raw_data_copied_bytes': 0, 'network_calls': 0, 'llm_calls': 0, 'adjustment_bridge_verified': False,
            'limitations': ['Source consistency check only; no point-in-time, vendor or corporate-action certification.',
                           'A reset signature is an unexplained scale transition, not a proven economic loss or a proven producer error.',
                           'Missing price endpoints remain a separate coverage problem; no filling, clipping or automatic rescaling.',
                           'Failure blocks the entire experiment before computation; never use a closing-price audit as an opening trading rule.',
                           'A passing check does not establish executable returns or a useful factor.']}


def require_price_integrity(audit, archive_sha256=None, *, signal_first=None, last_exit=None, symbol_count=None):
    if (not isinstance(audit, dict) or audit.get('protocol') != PROTOCOL
            or audit.get('status') != 'no_detected_conflicts' or audit.get('issue_count') != 0
            or not audit.get('coverage', {}).get('reported_return_comparisons')
            or audit.get('coverage', {}).get('missing_metadata')
            or audit.get('coverage', {}).get('symbols_without_return_comparisons')
            or audit.get('reason_counts') or audit.get('findings_sha256') != hashlib.sha256(b'').hexdigest()
            or audit.get('tolerances') != {'return_absolute': RETURN_ATOL, 'factor_relative': FACTOR_RTOL, 'unit_close_absolute': 2e-6}
            or (signal_first is not None and audit.get('scope', {}).get('signal_first') != signal_first)
            or (last_exit is not None and audit.get('scope', {}).get('last') != last_exit)
            or (symbol_count is not None and audit.get('coverage', {}).get('historical_symbols') != symbol_count)
            or (archive_sha256 is not None and audit.get('archive', {}).get('sha256') != archive_sha256)):
        raise ValueError('Chinese price integrity blocked or unverified; run china-price-audit before calculating factors or returns. No automatic price rescaling is allowed.')


def render_price_audit(record):
    esc = html.escape
    return ('<h2>中国数据价格口径检查</h2><p class="banner">状态：'+esc(record['status'])+
            '。发现未解释的价格跳变或缺少验证信息时，整个实验停止。旧结果保留，不能作为可比较收益。</p>'
            '<p>此检查不修复价格、不验证可成交收益，也不提供开盘时可用的交易信号。</p><pre>'+
            esc(json.dumps({k: v for k, v in record.items() if k not in {'calendar_alignment'}}, ensure_ascii=False, indent=2))+'</pre>')
