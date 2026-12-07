"""Bounded monthly industry returns for a U.S. seasonality proxy experiment."""
import hashlib
import io
import zipfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .factor_data import ROOT, parse_factor_archive
from .network import request_bytes
from .source_csv import bounded_lines, numeric_block

URL = ROOT + '49_Industry_Portfolios_CSV.zip'
METHOD_URL = 'https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html'
FACTOR_COLUMNS = ('Mkt-RF', 'SMB', 'HML', 'RF', 'Mom')


def validate_monthly(frame):
    if (not isinstance(frame, pd.DataFrame) or not isinstance(frame.index, pd.PeriodIndex)
            or frame.index.freqstr != 'M' or not 600 <= len(frame) <= 1200
            or frame.shape[1] != 54 or tuple(frame.columns[-5:]) != FACTOR_COLUMNS
            or len(set(frame.columns)) != 54 or any(not isinstance(c, str) or not c.strip() for c in frame.columns)
            or not frame.index.equals(pd.period_range('1969-07', frame.index[-1], freq='M'))):
        raise ValueError('Require complete 1969-onward monthly 49-industry plus FF3/RF/Mom inputs, 600..1200 months.')
    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values[:, :49] <= -1).any() or (frame['RF'] <= -1).any():
        raise ValueError('Missing or invalid monthly returns; no filling, dropping industries or clipping.')
    return frame


def parse_monthly_industry(payload):
    if len(payload) > 2 * 1024**2:
        raise ValueError('Monthly industry archive exceeds 2 MiB.')
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        members = archive.infolist()
        if len(members) != 1 or not members[0].filename.lower().endswith('.csv') or members[0].file_size > 4 * 1024**2:
            raise ValueError('Unexpected or oversized monthly industry archive.')
        with archive.open(members[0]) as member:
            lines = bounded_lines(member, max_bytes=4 * 1024**2)
            for line in lines:
                if line == 'Average Value Weighted Returns -- Monthly':
                    header = next(lines, '')
                    columns = tuple(x.strip() for x in header.split(',')[1:])
                    if not header.startswith(',') or len(columns) != 49:
                        raise ValueError('Monthly industry section has the wrong header.')
                    frame = numeric_block(lines, columns, key_width=6, first_key='196907', last_key='220012', max_cells=1200*49)
                    frame.index = frame.index.to_period('M')
                    return frame
    raise ValueError('Monthly value-weighted industry section is missing.')


def fetch_seasonality_inputs():
    versions, frames = {}, {}
    sources = {'industry': URL, 'ff3': ROOT+'F-F_Research_Data_Factors_CSV.zip',
               'momentum': ROOT+'F-F_Momentum_Factor_CSV.zip'}
    for name, url in sources.items():
        payload = request_bytes(url, max_bytes=2 * 1024**2)
        frame = (parse_monthly_industry(payload) if name == 'industry' else
                 parse_factor_archive(payload, ('Mom',) if name == 'momentum' else FACTOR_COLUMNS[:4], 'monthly', '1969-07'))
        frames[name] = frame
        versions[name] = {'url': url, 'sha256': hashlib.sha256(payload).hexdigest(), 'download_bytes': len(payload)}
    if not all(frame.index.equals(frames['industry'].index) for frame in frames.values()):
        raise ValueError('Industry and factor source calendars disagree; refusing an inner join.')
    monthly = validate_monthly(pd.concat(list(frames.values()), axis=1))
    return monthly, {'provider': 'dartmouth_us_monthly_49_industry_and_ff3_mom',
        'source_scope': 'dartmouth_us_monthly_49_industry_and_ff3_mom', 'research_domain': 'us_equity',
        'method_url': METHOD_URL, 'files': versions, 'raw_data_retained': False,
        'download_bytes': sum(v['download_bytes'] for v in versions.values()),
        'retrieved_utc': datetime.now(timezone.utc).isoformat(), 'first_month': str(monthly.index[0]),
        'last_month': str(monthly.index[-1]), 'frequency': 'official_monthly',
        'vintage': 'Current revised portfolios, not point-in-time stock data or tradable securities.'}
