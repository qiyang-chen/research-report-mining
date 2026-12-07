"""Reproducible in-memory ZIP parsing benchmark, with an archived whole-text path."""

import gc
import hashlib
import io
import platform
import re
import statistics
import time
import tracemalloc
import zipfile

import numpy as np
import pandas as pd

from .industry import parse_industry_zip
from .performance import implementation_digest


def _fixture(rows, columns):
    rng = np.random.default_rng(317)
    dates = pd.bdate_range('1980-01-01', periods=rows)
    values = rng.normal(0, 1.5, (rows, columns))
    header = ',' + ','.join('sector' + str(i) for i in range(columns))
    lines = [d.strftime('%Y%m%d') + ',' + ','.join(f'{x:.8f}' for x in row) for d, row in zip(dates, values)]
    content = ('notes\nAverage Value Weighted Returns -- Daily\n' + header + '\n' + '\n'.join(lines) +
               '\n\nAverage Equal Weighted Returns -- Daily\n' + header + '\n' + lines[0] + '\n').encode()
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', zipfile.ZIP_DEFLATED) as archive:
        info = zipfile.ZipInfo('fixture.csv', date_time=(2000, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        archive.writestr(info, content)
    return stream.getvalue(), len(content)


def _whole_text_reference(payload, start='1990-01-01', end='2025-12-31'):
    """0.6 industry parsing algorithm, generalized only from 12 to 49 columns.

    Benchmark reference only: production imports never call this whole-text path.
    This is not a formerly deployed 49-industry data reader or a network test.
    """
    start_key, end_key = pd.Timestamp(start).strftime('%Y%m%d'), pd.Timestamp(end).strftime('%Y%m%d')
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        with archive.open(archive.infolist()[0]) as member:
            header, rows, active = None, [], False
            for raw in member:
                line = raw.decode('utf-8-sig').strip()
                if 'Average Value Weighted Returns -- Daily' in line:
                    active = True
                    continue
                if not active:
                    continue
                if header is None:
                    if line.startswith(','):
                        header = line
                    continue
                if not re.match(r'^\d{8}\s*,', line):
                    if rows:
                        break
                    continue
                date_key = line.split(',', 1)[0].strip()
                if start_key <= date_key <= end_key:
                    rows.append(line)
    frame = pd.read_csv(io.StringIO('\n'.join([header, *rows])), index_col=0)
    frame.index = pd.to_datetime(frame.index.astype(str), format='%Y%m%d')
    frame.columns = frame.columns.str.strip()
    return frame.apply(pd.to_numeric, errors='raise').replace([-99.99, -999.0], np.nan) / 100


def benchmark_source_reader(repeats=3, *, rows=12000):
    if not isinstance(repeats, int) or not 1 <= repeats <= 5 or not 4000 <= rows <= 16000:
        raise ValueError('Use 1..5 repeats and 4000..16000 fixture rows.')
    payload, expanded_bytes = _fixture(rows, 49)
    readers = {'chunked': lambda: parse_industry_zip(payload, '1990-01-01', '2025-12-31', portfolio_count=49),
               'whole_text_reference': lambda: _whole_text_reference(payload)}
    timings = {name: [] for name in readers}
    difference, selected_rows = 0.0, None
    for repeat in range(repeats):
        output = {}
        for name in (list(readers) if repeat % 2 == 0 else list(reversed(readers))):
            before = time.perf_counter(); output[name] = readers[name]()
            timings[name].append(time.perf_counter() - before)
        pd.testing.assert_frame_equal(output['chunked'], output['whole_text_reference'])
        difference = max(difference, float(np.max(np.abs(output['chunked'].to_numpy() - output['whole_text_reference'].to_numpy()))))
        selected_rows = len(output['chunked'])
    del output
    peaks = {}
    for name, reader in readers.items():
        gc.collect()
        tracemalloc.start()
        try:
            output = reader()
            peaks[name] = tracemalloc.get_traced_memory()[1]
            del output
        finally:
            tracemalloc.stop()
    median = {name: statistics.median(values) for name, values in timings.items()}
    return {'kind': 'official_source_reader_performance', 'data_kind': 'synthetic',
            'implementation_sha256': implementation_digest(), 'raw_data_retained': False,
            'fixture': {'days': rows, 'columns': 49, 'selected_rows': selected_rows, 'seed': 317,
                        'zip_bytes': len(payload), 'expanded_member_bytes': expanded_bytes,
                        'sha256': hashlib.sha256(payload).hexdigest(), 'repeats': repeats},
            'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__},
            'median_seconds': median, 'timings': timings,
            'speedup': median['whole_text_reference'] / median['chunked'],
            'tracemalloc_peak_bytes': peaks, 'traced_peak_reduction_fraction': 1 - peaks['chunked'] / peaks['whole_text_reference'],
            'maximum_numeric_difference': difference,
            'limitations': ['Synthetic in-memory compressed source with a later equal-weight block; no file is created or downloaded.',
                            'Whole-text comparison freezes the previous parsing approach with 49 columns; it was not previously a deployed 49-industry reader.',
                            'CPU timing excludes fixture construction, downloads and memory tracing; ordering alternates. Traced peaks exclude the already resident input ZIP and are not total process RSS.',
                            'Both paths return the entire selected numeric panel; memory remains proportional to selected cells, bounded at two million in production.']}


def _whole_factor_reference(payload, columns, frequency, start='1964-01'):
    """Frozen 0.6 factor parser, used only by the explicit reader verification."""
    width = 8 if frequency == 'daily' else 6
    pattern = re.compile(r'^\s*(\d{' + str(width) + r'})\s*,')
    header, rows, started = None, [], False
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        with archive.open(archive.infolist()[0]) as member:
            for raw in member:
                line = raw.decode('utf-8-sig').strip()
                if header is None:
                    if line.startswith(',') and tuple(x.strip() for x in line.split(',')[1:]) == columns:
                        header = line
                    continue
                match = pattern.match(line)
                if not match:
                    if started:
                        break
                    continue
                started = True
                if match.group(1)[:6] >= start.replace('-', ''):
                    rows.append(line)
    frame = pd.read_csv(io.StringIO('\n'.join([header, *rows])), index_col=0)
    frame.columns = frame.columns.str.strip()
    frame.index = pd.to_datetime(frame.index.astype(str), format='%Y%m%d' if width == 8 else '%Y%m')
    if frequency == 'monthly':
        frame.index = frame.index.to_period('M')
    return frame.apply(pd.to_numeric, errors='raise').replace([-99.99, -999.0], np.nan) / 100


def verify_official_source_readers():
    """Explicit seven-source network check; retain hashes/results, never payloads."""
    from .factor_data import FILES, ROOT, parse_factor_archive
    from .industry import INDUSTRY_SOURCES
    from .network import request_bytes
    checks = []

    def retain(name, url, payload, actual, expected):
        pd.testing.assert_frame_equal(actual, expected)
        checks.append({'source': name, 'url': url, 'sha256': hashlib.sha256(payload).hexdigest(),
                       'download_bytes': len(payload), 'rows': len(actual), 'columns': len(actual.columns),
                       'maximum_numeric_difference': float(np.max(np.abs(actual.to_numpy() - expected.to_numpy()))),
                       'date_and_schema_equal': True})

    for count, (url, _, cap, _) in INDUSTRY_SOURCES.items():
        payload = request_bytes(url, max_bytes=cap)
        actual = parse_industry_zip(payload, portfolio_count=count)
        expected = _whole_text_reference(payload, end='2200-12-31')
        retain('industry' + str(count), url, payload, actual, expected)
    del actual, expected, payload
    for key, filename in {**FILES, 'ff3_daily': 'F-F_Research_Data_Factors_daily_CSV.zip'}.items():
        columns = (('Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'RF') if key.startswith('ff5') else
                   ('Mkt-RF', 'SMB', 'HML', 'RF') if key.startswith('ff3') else ('Mom',))
        frequency = 'daily' if key.endswith('daily') else 'monthly'
        url = ROOT + filename
        payload = request_bytes(url)
        actual = parse_factor_archive(payload, columns, frequency)
        expected = _whole_factor_reference(payload, columns, frequency)
        retain(key, url, payload, actual, expected)
    return {'kind': 'official_source_reader_parity_validation', 'implementation_sha256': implementation_digest(),
            'checks': checks, 'files_checked': len(checks), 'raw_data_retained': False,
            'maximum_numeric_difference': max(c['maximum_numeric_difference'] for c in checks),
            'limitations': ['Verifies numeric/date/schema equivalence of chunked parsing and the previous whole-text parsing algorithm on the same seven current payloads.',
                            'This does not validate historical data availability or certify source correctness. No factor experiments are rerun and no source data is persisted.',
                            'Source revisions can change a future verification; compare the saved per-file SHA-256 before treating runs as the same inputs.']}
