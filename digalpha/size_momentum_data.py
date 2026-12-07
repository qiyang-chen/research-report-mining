"""Bounded U.S. size/momentum monthly portfolios; no daily or individual-stock cache."""

import hashlib
import io
import zipfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .factor_data import ROOT, parse_factor_archive
from .network import request_bytes
from .source_csv import bounded_lines, numeric_block

SIZE_MOM_URL = ROOT + '6_Portfolios_ME_Prior_12_2_CSV.zip'
SOURCE_COLUMNS = ('SMALL LoPRIOR', 'ME1 PRIOR2', 'SMALL HiPRIOR', 'BIG LoPRIOR', 'ME2 PRIOR2', 'BIG HiPRIOR')
EXTREMES = ('small_low', 'small_high', 'big_low', 'big_high')
INPUT_COLUMNS = tuple(w+'_'+c for w in ('vw', 'ew') for c in EXTREMES) + ('Mom', 'Mkt-RF', 'SMB', 'RF')
SECTIONS = {'Average Value Weighted Returns -- Monthly': 'vw', 'Average Equal Weighted Returns -- Monthly': 'ew'}


def parse_size_momentum(payload):
    if len(payload) > 2 * 1024**2:
        raise ValueError('Size/momentum archive exceeds 2 MiB.')
    frames = {}
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        members = archive.infolist()
        if len(members) != 1 or not members[0].filename.lower().endswith('.csv') or members[0].file_size > 2 * 1024**2:
            raise ValueError('Unexpected size/momentum archive members.')
        with archive.open(members[0]) as stream:
            lines = bounded_lines(stream, max_bytes=2 * 1024**2)
            for line in lines:
                if line not in SECTIONS:
                    continue
                weighting = SECTIONS[line]
                if weighting in frames:
                    raise ValueError('Duplicate monthly weighting section.')
                header = next(lines, '')
                if not header.startswith(',') or tuple(c.strip() for c in header.split(',')[1:]) != SOURCE_COLUMNS:
                    raise ValueError('Unexpected size/momentum column order.')
                frame = numeric_block(lines, SOURCE_COLUMNS, key_width=6, first_key='196401', last_key='220012')
                frame.index = frame.index.to_period('M')
                if (not len(frame) or not frame.index.equals(pd.period_range('1964-01', frame.index[-1], freq='M'))
                        or not np.isfinite(frame.to_numpy()).all() or (frame <= -1).any().any()):
                    raise ValueError('Incomplete size/momentum monthly calendar or invalid portfolio returns.')
                frame = frame.iloc[:, [0, 2, 3, 5]].copy()
                frame.columns = [weighting+'_'+c for c in EXTREMES]
                frames[weighting] = frame
    if set(frames) != {'vw', 'ew'} or not frames['vw'].index.equals(frames['ew'].index):
        raise ValueError('Both monthly weighting sections must have exactly matching calendars.')
    return pd.concat([frames['vw'], frames['ew']], axis=1)


def fetch_size_momentum_inputs():
    versions = {}

    def fetch(name, url):
        payload = request_bytes(url, max_bytes=2 * 1024**2)
        versions[name] = {'url': url, 'sha256': hashlib.sha256(payload).hexdigest(), 'download_bytes': len(payload)}
        return payload

    legs = parse_size_momentum(fetch('size_momentum', SIZE_MOM_URL))
    mom = parse_factor_archive(fetch('momentum', ROOT+'F-F_Momentum_Factor_CSV.zip'), ('Mom',), 'monthly')
    market = parse_factor_archive(fetch('market', ROOT+'F-F_Research_Data_Factors_CSV.zip'), ('Mkt-RF', 'SMB', 'HML', 'RF'), 'monthly')
    if not legs.index.equals(mom.index) or not legs.index.equals(market.index):
        raise ValueError('Size/momentum and factor source calendars disagree; no intersection or fill.')
    frame = pd.concat([legs, mom, market[['Mkt-RF', 'SMB', 'RF']]], axis=1)
    return frame, {'provider': 'dartmouth_us_monthly_size_momentum_2x3', 'source_scope': 'dartmouth_us_size_momentum_2x3',
        'research_domain': 'us_equity', 'files': versions, 'download_bytes': sum(v['download_bytes'] for v in versions.values()),
        'retrieved_utc': datetime.now(timezone.utc).isoformat(), 'raw_data_retained': False, 'daily_files_downloaded': False,
        'monthly_first': str(frame.index[0]), 'monthly_last': str(frame.index[-1]),
        'construction_url': 'https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_6_port_form_sz_pr_12_2.html',
        'size_definition': 'Monthly NYSE median market equity; not a microcap exclusion or a modern fixed capitalization threshold.',
        'signal_definition': 'NYSE 30/70 breakpoints on prior (2-12) returns; portfolios formed at end t-1 for return month t.',
        'vintage': 'Current revised public historical portfolios; no individual constituents, turnover or point-in-time release history.'}
