"""Diagnose return conventions and normalization bridges without editing prices."""
from collections import Counter
import hashlib
import html
import json
import zipfile

import numpy as np

from .china_data import _ordinary, _metadata, _aligned_calendar, monthly_schedule, _series, file_digest
from .china_price_integrity import RETURN_ATOL, transition_findings

PROTOCOL = 'cn_return_basis_diagnostic_v1'
LABELS = ('both_conventions_match', 'adjusted_only', 'raw_only', 'neither_matches')
BRIDGE_WINDOW = 3
SCALE_RTOL = 1e-5


def classify_returns(close, factor, change):
    """Classify evidence; agreement on flat-factor days cannot identify a basis."""
    close, factor, change = [np.asarray(a, dtype=float) for a in (close, factor, change)]
    if close.ndim != 1 or len(close) < 2 or any(a.shape != close.shape for a in (factor, change)):
        raise ValueError('Return convention inputs must share a chronological axis of at least two dates.')
    valid = np.isfinite(close) & (close > 0) & np.isfinite(factor) & (factor > 0)
    pairs = valid[:-1] & valid[1:] & np.isfinite(change[1:])
    adjusted = np.full(len(close)-1, np.nan)
    raw = np.full(len(close), np.nan)
    np.divide(close[1:], close[:-1], out=adjusted, where=pairs)
    adjusted -= 1
    np.divide(close, factor, out=raw, where=valid)
    raw_return = np.full(len(close)-1, np.nan)
    np.divide(raw[1:], raw[:-1], out=raw_return, where=pairs)
    raw_return -= 1
    a = np.abs(adjusted-change[1:]) <= RETURN_ATOL
    b = np.abs(raw_return-change[1:]) <= RETURN_ATOL
    codes = np.full(len(close)-1, -1, dtype=np.int8)
    for index, mask in enumerate((a & b, a & ~b, ~a & b, ~a & ~b)):
        codes[pairs & mask] = index
    return codes, adjusted, raw_return


def bridge_candidate(close, reference_close, boundary):
    """Require adjacent overlapping quotes on both sides; never assume zero return.

    A constant scale against another series is an algebraic candidate only.
    Source independence, adjustment meaning and corporate actions remain unverified.
    These retrospective windows must never become opening trading information.
    """
    close, reference_close = [np.asarray(a, dtype=float) for a in (close, reference_close)]
    if close.ndim != 1 or reference_close.shape != close.shape or type(boundary) is not int or not 0 < boundary < len(close):
        raise ValueError('Bridge inputs or boundary index are invalid.')
    if boundary < BRIDGE_WINDOW or boundary+BRIDGE_WINDOW > len(close):
        return {'status': 'unresolved', 'reason': 'insufficient_adjacent_window'}
    left, right = boundary-BRIDGE_WINDOW, boundary+BRIDGE_WINDOW
    ref = reference_close[left:right]
    values = close[left:right]
    if not (np.isfinite(ref).all() and (ref > 0).all()):
        return {'status': 'unresolved', 'reason': 'reference_missing_adjacent_prices'}
    if not (np.isfinite(values).all() and (values > 0).all()):
        return {'status': 'unresolved', 'reason': 'source_missing_adjacent_prices'}
    ratio = ref/values
    before, after = ratio[:BRIDGE_WINDOW], ratio[BRIDGE_WINDOW:]
    if not (np.allclose(before, before[0], rtol=SCALE_RTOL, atol=0)
            and np.allclose(after, after[0], rtol=SCALE_RTOL, atol=0)):
        return {'status': 'unresolved', 'reason': 'nonconstant_reference_scale'}
    scale = float(after[0]/before[0])
    if np.isclose(scale, 1, rtol=SCALE_RTOL, atol=0):
        return {'status': 'unresolved', 'reason': 'reference_does_not_resolve_scale_change'}
    return {'status': 'candidate_only', 'reason': 'constant_scale_on_both_sides',
            'post_segment_multiplier': scale,
            'reference_boundary_ratio': float(reference_close[boundary]/reference_close[boundary-1]),
            'application_allowed': False}


def audit_return_basis(qlib_zip, context_root, reference_zip, universe='csi500'):
    source = _ordinary(qlib_zip, 512*1024**2)
    reference = _ordinary(reference_zip, 512*1024**2)
    if source.resolve() == reference.resolve():
        raise ValueError('Use a distinct reference archive; the source cannot validate itself.')
    stats_before = [p.stat() for p in (source, reference)]
    totals = Counter()
    overlaps = {field: Counter() for field in ('close', 'factor', 'change')}
    missing = {'source': Counter(), 'reference': Counter()}
    bridges = Counter()
    examples = {key: [] for key in ('adjusted_only', 'raw_only', 'neither_matches', 'bridge')}
    digest = hashlib.sha256()
    read_bytes = 0

    def evidence(row, category):
        digest.update(json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()+b'\n')
        if len(examples[category]) < 8:
            examples[category].append(row)

    with zipfile.ZipFile(source) as archive, zipfile.ZipFile(reference) as other:
        original, intervals = _metadata(archive, universe)
        previous, _ = _metadata(other, universe)
        calendar, calendar_audit = _aligned_calendar(original, context_root)
        schedule = monthly_schedule(calendar, intervals)
        first, last = schedule[0][0]-20, schedule[-1][2]
        selected_calendar = calendar[first:last+1]
        daily_counts = np.zeros((len(selected_calendar), len(LABELS)), dtype=np.int64)
        reset_counts = np.zeros(len(selected_calendar), dtype=np.int64)
        positions = calendar.get_indexer(original)
        ref_positions = calendar.get_indexer(previous)
        ref_keep = ref_positions >= 0
        common = selected_calendar.isin(original) & selected_calendar.isin(previous)
        for symbol in sorted(intervals):
            data, older = {}, {}
            for field in ('close', 'factor', 'change'):
                for z, axis, pos, keep, destination, key in (
                    (archive, original, positions, np.ones(len(original), bool), data, 'source'),
                    (other, previous, ref_positions, ref_keep, older, 'reference')):
                    aligned = np.full(len(calendar), np.nan)
                    try:
                        values, size = _series(z, symbol, field, len(axis))
                        read_bytes += size
                        if read_bytes > 256*1024**2:
                            raise ValueError('Paired archive scan exceeds 256 MiB uncompressed.')
                        aligned[pos[keep]] = values[keep]
                    except KeyError:
                        missing[key][field] += 1
                    destination[field] = aligned[first:last+1]
                # Compare only actual common calendar dates, including missing-value disagreements.
                a, b = data[field][common], older[field][common]
                finite = np.isfinite(a) & np.isfinite(b)
                overlaps[field]['finite_pairs'] += int(finite.sum())
                overlaps[field]['unequal_finite_pairs'] += int((a[finite] != b[finite]).sum())
                overlaps[field]['missing_value_disagreements'] += int((np.isfinite(a) != np.isfinite(b)).sum())
            codes, adjusted, raw = classify_returns(data['close'], data['factor'], data['change'])
            for code, label in enumerate(LABELS):
                mask = codes == code
                totals[label] += int(mask.sum())
                daily_counts[1:, code] += mask
                if code:
                    for k in np.flatnonzero(mask):
                        evidence({'symbol': symbol, 'date': str(selected_calendar[k+1].date()), 'classification': label,
                                  'adjusted_return': float(adjusted[k]), 'raw_return': float(raw[k]),
                                  'reported_change': float(data['change'][k+1])}, label)
            totals['unclassified_transitions'] += int((codes == -1).sum())
            findings, _ = transition_findings(data['close'], data['factor'], data['change'])
            for row in findings:
                if row['reason'] != 'normalization_reset_signature':
                    continue
                k = row['index']
                reset_counts[k] += 1
                candidate = bridge_candidate(data['close'], older['close'], k)
                bridges[candidate['reason']] += 1
                evidence({'symbol': symbol, 'date': str(selected_calendar[k].date()), **candidate}, 'bridge')
    identities = []
    for p, before in zip((source, reference), stats_before):
        sha = file_digest(p)
        after = p.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError('Source archive changed during return-basis diagnosis.')
        identities.append({'file': p.name, 'bytes': before.st_size, 'sha256': sha})
    boundaries = []
    for k in sorted(np.flatnonzero(reset_counts), key=lambda i: (-reset_counts[i], i))[:30]:
        boundaries.append({'date': str(selected_calendar[k].date()), 'reset_symbols': int(reset_counts[k]),
                           'before': dict(zip(LABELS, map(int, daily_counts[:k].sum(axis=0)))),
                           'from_boundary': dict(zip(LABELS, map(int, daily_counts[k:].sum(axis=0))))})
    years = []
    for year in sorted(set(selected_calendar.year)):
        years.append({'year': int(year), **dict(zip(LABELS, map(int, daily_counts[selected_calendar.year == year].sum(axis=0))))})
    return {'kind': 'china_return_basis_audit', 'protocol': PROTOCOL, 'universe': universe, 'status': 'diagnosed',
            'data_kind': 'source_contract_diagnostic', 'is_new_market_validation': False,
            'archive': identities[0], 'reference_archive': identities[1], 'research_admission': 'not_granted',
            'scope': {'first': str(selected_calendar[0].date()), 'last': str(selected_calendar[-1].date()),
                      'historical_symbols': len(intervals), 'reference_calendar_last': str(previous[-1].date())},
            'convention_counts': dict(totals), 'yearly_convention_evidence': years,
            'normalization_boundaries': boundaries, 'boundary_dates_truncated': int((reset_counts > 0).sum()) > len(boundaries),
            'bridge_counts': dict(sorted(bridges.items())), 'overlap': {key: dict(value) for key, value in overlaps.items()},
            'missing_members': {key: dict(value) for key, value in missing.items()},
            'examples': examples, 'evidence_sha256': digest.hexdigest(),
            'reference_independence_verified': False, 'same_archive_content': identities[0]['sha256'] == identities[1]['sha256'],
            'calendar_alignment': calendar_audit, 'feature_bytes_read': read_bytes,
            'method': {'return_absolute_tolerance': RETURN_ATOL, 'scale_relative_tolerance': SCALE_RTOL,
                       'adjacent_observations_each_side': BRIDGE_WINDOW,
                       'source_conventions_inferred_for_admission': False, 'prices_modified': False},
            'raw_data_copied_bytes': 0, 'network_calls': 0, 'llm_calls': 0,
            'limitations': ['Numerical classification of field meaning; matching flat-factor dates cannot distinguish conventions.',
                           'Normalized close and close/factor test different economic quantities; neither is automatically certified.',
                           'Reference overlap is an algebraic check, not independent vendor or corporate-action evidence.',
                           'A candidate multiplier never changes research inputs or clears the price integrity gate.',
                           'Overlap windows include later observations for retrospective diagnostics, never for opening decisions.',
                           'Finite overlap equality does not establish complete coverage; missing-value disagreements are counted separately.']}


def render_basis_audit(record):
    return ('<h2>收益字段口径与价格衔接证据</h2><p class="banner">诊断完成不等于允许回测。'
            '相同口径的收益才可以比较；候选比例未应用到任何价格。</p><pre>'+
            html.escape(json.dumps({k: v for k, v in record.items() if k != 'calendar_alignment'}, ensure_ascii=False, indent=2))+'</pre>')
