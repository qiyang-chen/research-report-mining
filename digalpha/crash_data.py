"""Author-published momentum deciles: bounded streaming TAR, never extracted to disk."""

import gzip
import hashlib
import io
import tarfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .factor_data import ROOT, parse_factor_archive
from .network import request_bytes

DM_URL = 'https://kentdaniel.net/data/momentum/DM_data_2017_03.tar.gz'
GROUPS = ('all_firms', 'nyse')
TOTAL_FILES = {f'{frequency}_m_pt_{prefix}tot.txt': (group, frequency)
               for group, prefix in (('all_firms', ''), ('nyse', 'nyse_'))
               for frequency in ('d', 'm')}
ALLOWED_FILES = {f'{frequency}_m_pt_{prefix}{sort}.txt'
                 for frequency in ('d', 'm') for prefix in ('', 'nyse_')
                 for sort in ('tot', 'ind', 'res')}


class LimitedReader:
    """Count actual decompressed bytes, including TAR padding and skipped members."""
    def __init__(self, stream, maximum):
        self.stream, self.remaining = stream, maximum

    def read(self, size=-1):
        size = self.remaining + 1 if size < 0 else min(size, self.remaining + 1)
        value = self.stream.read(size)
        self.remaining -= len(value)
        if self.remaining < 0:
            raise ValueError('Expanded author archive exceeds 72 MiB.')
        return value


class NonSeekingReader(io.RawIOBase):
    """Hide TAR stream seekability from pandas' text wrapper."""
    def __init__(self, stream):
        self.stream = stream

    def readable(self):
        return True

    def readinto(self, buffer):
        value = self.stream.read(len(buffer))
        buffer[:len(value)] = value
        return len(value)


def parse_deciles(stream, frequency):
    """Five fields: YYYYMMDD, decile, decimal return, mean market equity, firm count."""
    if frequency not in {'d', 'm'}:
        raise ValueError('Unknown author data frequency.')
    dates, values, last_key, rows, unassigned = [], [], 0, 0, 0
    pending = np.empty((0, 5))
    reader = io.BufferedReader(NonSeekingReader(stream), buffer_size=128 * 1024)
    for chunk in pd.read_csv(reader, sep=r'\s+', header=None, dtype=float, na_values=['.'], chunksize=20000):
        a = chunk.to_numpy()
        rows += len(a)
        if rows > 300000 or a.shape[1] != 5 or not np.isfinite(a[:, [0, 2, 3, 4]]).all():
            raise ValueError('Invalid or oversized author decile table.')
        unassigned += int(np.isnan(a[:, 1]).sum())
        a = np.concatenate([pending, a[~np.isnan(a[:, 1])]])
        stop = len(a) // 10 * 10
        pending, a = a[stop:].copy(), a[:stop]
        if not len(a):
            continue
        groups = a.reshape(-1, 10, 5)
        keys = groups[:, 0, 0]
        if (not np.array_equal(groups[:, :, 1], np.broadcast_to(np.arange(1, 11), groups[:, :, 1].shape))
                or not (groups[:, :, 0] == keys[:, None]).all()
                or (keys != np.floor(keys)).any() or keys[0] <= last_key or (np.diff(keys) <= 0).any()
                or (a[:, 2] <= -1).any() or (a[:, 3:] <= 0).any() or (a[:, 4] != np.floor(a[:, 4])).any()):
            raise ValueError('Author dates, deciles, returns or constituent metadata are invalid.')
        index = pd.to_datetime(keys.astype(np.int64).astype(str), format='%Y%m%d', errors='raise')
        if frequency == 'm':
            index = index.to_period('M')
        dates.extend(index)
        values.append(groups[:, :, 2].copy())
        last_key = keys[-1]
    if not values or len(pending):
        raise ValueError('Empty or incomplete author decile table.')
    index = pd.PeriodIndex(dates, freq='M') if frequency == 'm' else pd.DatetimeIndex(dates)
    frame = pd.DataFrame(np.concatenate(values), index=index, columns=[f'D{i}' for i in range(1, 11)])
    if frequency == 'm' and not index.equals(pd.period_range(index[0], index[-1], freq='M')):
        raise ValueError('Author monthly calendar has gaps.')
    frame.attrs['excluded_unassigned_decile_rows'] = unassigned
    return frame


def parse_momentum_archive(payload):
    if len(payload) > 20 * 1024**2:
        raise ValueError('Author archive exceeds 20 MiB compressed.')
    frames, seen, sizes = {}, set(), {}
    with gzip.GzipFile(fileobj=io.BytesIO(payload)) as expanded:
        bounded = LimitedReader(expanded, 72 * 1024**2)
        with tarfile.open(fileobj=bounded, mode='r|') as archive:
            for member in archive:
                if (member.name not in ALLOWED_FILES or member.name in seen or not member.isfile()
                        or member.size > 11 * 1024**2 or member.size <= 0):
                    raise ValueError('Unexpected, duplicate, linked or oversized author archive member.')
                seen.add(member.name)
                sizes[member.name] = member.size
                if member.name in TOTAL_FILES:
                    with archive.extractfile(member) as stream:
                        frames[TOTAL_FILES[member.name]] = parse_deciles(stream, TOTAL_FILES[member.name][1])
    if seen != ALLOWED_FILES:
        raise ValueError('Author archive is missing expected members.')
    for frequency in ('d', 'm'):
        if not frames[('all_firms', frequency)].index.equals(frames[('nyse', frequency)].index):
            raise ValueError('Author breakpoint calendars disagree.')
    return frames, sizes


def reduce_momentum_inputs(frames, market):
    """Keep official monthly leg difference, never compound daily long-short spreads."""
    daily_index = frames[('all_firms', 'd')].index
    monthly_index = frames[('all_firms', 'm')].index
    if not daily_index.equals(market.index):
        raise ValueError('Author/market daily dates disagree; no silent intersection or filling.')
    periods = daily_index.to_period('M')
    counts = pd.Series(1, index=periods).groupby(level=0).sum()
    if not counts.index.equals(monthly_index) or (counts < 15).any():
        raise ValueError('Author daily/monthly coverage disagrees or contains a short month.')
    if not np.isfinite(market.to_numpy()).all() or ((market['Mkt-RF'] + market['RF']) <= -1).any():
        raise ValueError('Invalid market returns.')
    mkt = market['Mkt-RF'] + market['RF']
    log_month = np.log1p(mkt).groupby(periods).sum()
    market_24m = np.expm1(log_month.rolling(24, min_periods=24).sum())
    market_variance = market['Mkt-RF'].rolling(126, min_periods=126).var(ddof=1).groupby(periods).last()
    monthly, features, parity = {}, {}, {}
    for group in GROUPS:
        daily, monthly_legs = frames[(group, 'd')], frames[(group, 'm')]
        spread = daily['D10'] - daily['D1']
        monthly[group] = monthly_legs['D10'] - monthly_legs['D1']
        features[group] = pd.DataFrame({'market_24m': market_24m, 'market_variance': market_variance,
            'momentum_variance': spread.rolling(126, min_periods=126).var(ddof=1).groupby(periods).last()})
        # Daily files have five decimal places; reconciliation is diagnostic, not a repair.
        compounded = np.expm1(np.log1p(daily).groupby(periods).sum())
        error = (compounded - monthly_legs).abs().to_numpy()
        parity[group] = {'max_daily_compound_vs_published_monthly_leg_error': float(error.max()),
                         'median_absolute_error': float(np.median(error)),
                         'leg_months_with_error_above_10bps': int((error > .001).sum()),
                         'interpretation': 'Differences can exceed rounding; distinct published series, no silent reconciliation or assumption of identical holdings.',
                         'monthly_returns_used': 'author_published_D10_minus_D1',
                         'daily_returns_used': '126_session_variance_only'}
    return pd.DataFrame(monthly), features, {'daily_rows': len(daily_index), 'monthly_rows': len(monthly_index),
            'minimum_sessions_in_month': int(counts.min()), 'leg_reconciliation': parity}


def fetch_momentum_inputs(*, ca_bundle=None):
    payload = request_bytes(DM_URL, max_bytes=20 * 1024**2, ca_bundle=ca_bundle)
    archive_meta = {'url': DM_URL, 'sha256': hashlib.sha256(payload).hexdigest(), 'download_bytes': len(payload)}
    frames, sizes = parse_momentum_archive(payload)
    del payload
    dates = frames[('all_firms', 'd')].index
    url = ROOT + 'F-F_Research_Data_Factors_daily_CSV.zip'
    payload = request_bytes(url)
    market = parse_factor_archive(payload, ('Mkt-RF', 'SMB', 'HML', 'RF'), 'daily',
                                  str(dates[0].to_period('M')), str(dates[-1].to_period('M')))
    market_meta = {'url': url, 'sha256': hashlib.sha256(payload).hexdigest(), 'download_bytes': len(payload)}
    monthly, features, audit = reduce_momentum_inputs(frames, market)
    metadata = {'provider': 'daniel_moskowitz_published_deciles', 'source_scope': 'dm_2017_total_momentum_two_breakpoints',
                'research_domain': 'us_equity', 'raw_data_retained': False, 'author_vintage': '2017-03 through 2016-12',
                'files': {'author': archive_meta, 'market': market_meta}, 'archive_member_bytes': sizes,
                'excluded_unassigned_decile_rows': {name: frames[key].attrs['excluded_unassigned_decile_rows']
                                                    for name, key in TOTAL_FILES.items()},
                'download_bytes': archive_meta['download_bytes'] + market_meta['download_bytes'],
                'retrieved_utc': datetime.now(timezone.utc).isoformat(), 'audit': audit,
                'market_vintage': 'current French daily market, not original author-vintage CRSP market',
                'published_sample_not_fresh': True, 'tls_verification': 'explicit_CA_bundle' if ca_bundle else 'system_default'}
    return monthly, features, metadata
