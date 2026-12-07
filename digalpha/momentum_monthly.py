"""Current U.S. monthly momentum deciles, without mixing in daily-formed momentum."""

import hashlib
import io
import zipfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .factor_data import ROOT, parse_factor_archive
from .network import request_bytes
from .source_csv import bounded_lines, numeric_block

MOMENTUM_URL = ROOT + '10_Portfolios_Prior_12_2_CSV.zip'
MOMENTUM_COLUMNS = ('Lo PRIOR', 'PRIOR 2', 'PRIOR 3', 'PRIOR 4', 'PRIOR 5',
                    'PRIOR 6', 'PRIOR 7', 'PRIOR 8', 'PRIOR 9', 'Hi PRIOR')
RISK_GROUPS = ('monthly6', 'monthly12')


def parse_monthly_momentum(payload):
    if len(payload) > 2 * 1024**2:
        raise ValueError('Monthly decile archive exceeds 2 MiB.')
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        files = archive.infolist()
        if len(files) != 1 or not files[0].filename.lower().endswith('.csv') or files[0].file_size > 2 * 1024**2:
            raise ValueError('Unexpected monthly decile archive.')
        with archive.open(files[0]) as stream:
            lines = bounded_lines(stream, max_bytes=2 * 1024**2)
            for line in lines:
                if line.strip() == 'Value Weight Returns -- Monthly':
                    break
            else:
                raise ValueError('Missing value-weighted monthly decile section.')
            header = next(lines, '').strip()
            if tuple(x.strip() for x in header.split(',')[1:]) != MOMENTUM_COLUMNS or not header.startswith(','):
                raise ValueError('Unexpected monthly momentum columns.')
            frame = numeric_block(lines, MOMENTUM_COLUMNS, key_width=6, first_key='192701', last_key='220012')
    frame.index = frame.index.to_period('M')
    if (not len(frame) or not frame.index.equals(pd.period_range(frame.index[0], frame.index[-1], freq='M'))
            or not np.isfinite(frame.to_numpy()).all() or (frame <= -1).any().any()):
        raise ValueError('Incomplete monthly momentum calendar or invalid returns.')
    frame.columns = [f'D{i}' for i in range(1, 11)]
    return frame


def monthly_risk_inputs(legs, market):
    periods = market.index.to_period('M')
    counts = market.groupby(periods).size()
    if not counts.index.equals(legs.index) or (counts < 15).any():
        raise ValueError('Market/monthly momentum calendars differ or a month is incomplete.')
    if (market.index.has_duplicates or not market.index.is_monotonic_increasing
            or not np.isfinite(market.to_numpy()).all()):
        raise ValueError('Invalid daily market data.')
    total = market['Mkt-RF'] + market['RF']
    if (total <= -1).any():
        raise ValueError('Invalid market total return.')
    state = np.expm1(np.log1p(total).groupby(periods).sum().rolling(24, min_periods=24).sum())
    variance = market['Mkt-RF'].rolling(126, min_periods=126).var(ddof=1).groupby(periods).last()
    wml = legs['D10'] - legs['D1']
    features = {group: pd.DataFrame({'market_24m': state, 'market_variance': variance,
        'momentum_variance': wml.rolling(window, min_periods=window).var(ddof=1)})
        for group, window in zip(RISK_GROUPS, (6, 12))}
    return wml, features


def fetch_monthly_momentum_inputs():
    payload = request_bytes(MOMENTUM_URL)
    legs = parse_monthly_momentum(payload)
    versions = {'momentum': {'url': MOMENTUM_URL, 'sha256': hashlib.sha256(payload).hexdigest(), 'download_bytes': len(payload)}}
    url = ROOT + 'F-F_Research_Data_Factors_daily_CSV.zip'
    payload = request_bytes(url)
    market = parse_factor_archive(payload, ('Mkt-RF', 'SMB', 'HML', 'RF'), 'daily', str(legs.index[0]), str(legs.index[-1]))
    versions['market'] = {'url': url, 'sha256': hashlib.sha256(payload).hexdigest(), 'download_bytes': len(payload)}
    spread, features = monthly_risk_inputs(legs, market)
    identity = {'provider': 'french_monthly_momentum_deciles', 'source_scope': 'french_monthly_nyse_momentum_deciles',
        'research_domain': 'us_equity', 'files': versions, 'download_bytes': sum(v['download_bytes'] for v in versions.values()),
        'retrieved_utc': datetime.now(timezone.utc).isoformat(), 'raw_data_retained': False,
        'monthly_first': str(legs.index[0]), 'monthly_last': str(legs.index[-1]), 'monthly_count': len(legs),
        'market_daily_count': len(market), 'momentum_daily_file_downloaded': False,
        'return_definition': 'Monthly-formed, value-weighted NYSE-breakpoint deciles; official monthly D10-D1, decimal units.',
        'risk_definition': 'Sample variance of the same monthly spread over 6 or 12 complete months. Not daily-formed momentum variance.',
        'construction_url': 'https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_10_port_form_pr_12_2.html',
        'daily_non_equivalence_url': 'https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_10_port_form_pr_12_2_daily.html',
        'vintage': 'Current revised public history; not a frozen point-in-time release'}
    return spread, features, identity
