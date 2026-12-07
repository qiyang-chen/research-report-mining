"""Bounded official daily/monthly U.S. factor data, reduced in memory to monthly inputs."""

import hashlib
import io
import re
import zipfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .network import request_bytes
from .source_csv import bounded_lines, numeric_block


ROOT = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {
    "ff5_daily": "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
    "ff5_monthly": "F-F_Research_Data_5_Factors_2x3_CSV.zip",
    "momentum_daily": "F-F_Momentum_Factor_daily_CSV.zip",
    "momentum_monthly": "F-F_Momentum_Factor_CSV.zip",
}
FACTORS = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom")


def month_key(value):
    if not re.fullmatch(r"\d{4}-\d{2}", str(value)):
        raise ValueError("Use a complete calendar month in YYYY-MM format.")
    return pd.Period(value, freq="M")


def fetch_monthly_factors(start='1964-01', end=None):
    """Only two small monthly sources; daily data are unnecessary for factor mixtures."""
    first = month_key(start)
    if end and month_key(end) < first:
        raise ValueError('Start month is after end month.')
    frames, versions = {}, {}
    for key in ('ff5_monthly', 'momentum_monthly'):
        columns = ('Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'RF') if key.startswith('ff5') else ('Mom',)
        url = ROOT + FILES[key]
        payload = request_bytes(url)
        frames[key] = parse_factor_archive(payload, columns, 'monthly', start, end)
        versions[key] = {'url': url, 'sha256': hashlib.sha256(payload).hexdigest(), 'download_bytes': len(payload)}
    if not frames['ff5_monthly'].index.equals(frames['momentum_monthly'].index):
        raise ValueError('Published monthly factor calendars disagree; no intersection or fill.')
    frame = pd.concat([frames['ff5_monthly'].drop(columns='RF'), frames['momentum_monthly']], axis=1)
    if not frame.index.equals(pd.period_range(frame.index[0], frame.index[-1], freq='M')):
        raise ValueError('Monthly factor calendar is incomplete.')
    return frame, {'provider': 'dartmouth_us_published_monthly_factors',
        'source_scope': 'dartmouth_us_ff5_and_momentum', 'research_domain': 'us_equity', 'files': versions,
        'download_bytes': sum(v['download_bytes'] for v in versions.values()), 'raw_data_retained': False,
        'daily_files_downloaded': False, 'monthly_first': str(frame.index[0]), 'monthly_last': str(frame.index[-1]),
        'retrieved_utc': datetime.now(timezone.utc).isoformat(),
        'return_definition': 'Published monthly zero-investment HML, RMW and Mom spreads; no further RF subtraction. Mkt-RF, SMB and CMA retained for descriptive regressions.',
        'vintage': 'Current revised historical files; not original paper portfolios or point-in-time releases.'}


def parse_factor_archive(payload, columns, frequency, start="1964-01", end=None):
    """Select the published first numeric block, never the later annual table."""
    if frequency not in {"daily", "monthly"}:
        raise ValueError("Expected daily or monthly frequency.")
    first = month_key(start)
    last = month_key(end) if end else pd.Period("2200-12", freq="M")
    if first > last:
        raise ValueError("Start month is after end month.")
    first_key, last_key = first.strftime("%Y%m"), last.strftime("%Y%m")
    width = 8 if frequency == "daily" else 6
    header = None
    if len(payload) > 2 * 1024**2:
        raise ValueError("Factor ZIP exceeds 2 MiB.")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        files = [entry for entry in archive.infolist() if entry.filename.lower().endswith(".csv")]
        if len(files) != 1 or files[0].file_size > 5 * 1024**2:
            raise ValueError("Unexpected or oversized factor archive.")
        with archive.open(files[0]) as stream:
            lines = bounded_lines(stream, max_bytes=5 * 1024**2)
            for line in lines:
                if line.startswith(',') and tuple(x.strip() for x in line.split(',')[1:]) == tuple(columns):
                    header = line
                    break
            if header is None:
                raise ValueError('Requested official factor section is empty or its schema changed.')
            frame = numeric_block(lines, columns, key_width=width, first_key=first_key, last_key=last_key)
    if frequency == "monthly":
        frame.index = frame.index.to_period("M")
    if tuple(frame.columns) != tuple(columns) or frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError("Factor dates/schema must be ordered and unique.")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Missing/nonfinite published factor returns; no silent deletion.")
    return frame


def monthly_inputs(daily, monthly):
    """Calendar-month sample variance; exact cross-source alignment is mandatory."""
    if tuple(daily.columns) != FACTORS or tuple(monthly.columns) != FACTORS:
        raise ValueError("Require the six predeclared factors in order.")
    if not isinstance(daily.index, pd.DatetimeIndex) or not isinstance(monthly.index, pd.PeriodIndex):
        raise ValueError("Daily timestamps and monthly PeriodIndex are required.")
    for frame in (daily, monthly):
        if frame.index.has_duplicates or not frame.index.is_monotonic_increasing or not np.isfinite(frame.to_numpy()).all():
            raise ValueError("Factor inputs must be complete and ordered.")
    expected = pd.period_range(monthly.index[0], monthly.index[-1], freq="M")
    if not monthly.index.equals(expected):
        raise ValueError("Monthly factor calendar contains a missing month.")
    groups = daily.groupby(daily.index.to_period("M"))
    variance, counts = groups.var(ddof=1), groups.size()
    if not variance.index.equals(monthly.index) or (counts < 15).any():
        raise ValueError("Daily/monthly calendars differ or a month has fewer than 15 daily observations.")
    if not np.isfinite(variance.to_numpy()).all() or (variance <= 0).any().any():
        raise ValueError("Monthly realized variance must be strictly positive; no arbitrary floor.")
    return variance, counts


def fetch_factor_inputs(start="1964-01", end=None):
    # Validate before any network requests. Only four small allowlisted public files.
    first = month_key(start)
    if end and month_key(end) < first:
        raise ValueError("Start month is after end month.")
    frames, versions = {}, {}
    for key, filename in FILES.items():
        columns = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF") if key.startswith("ff5") else ("Mom",)
        frequency = "daily" if key.endswith("daily") else "monthly"
        payload = request_bytes(ROOT + filename, max_bytes=2 * 1024**2)
        frames[key] = parse_factor_archive(payload, columns, frequency, start, end)
        versions[key] = {"url": ROOT + filename, "sha256": hashlib.sha256(payload).hexdigest(),
                         "download_bytes": len(payload), "rows_selected": len(frames[key])}
    for frequency in ("daily", "monthly"):
        if not frames["ff5_" + frequency].index.equals(frames["momentum_" + frequency].index):
            raise ValueError("Official source calendars/vintages disagree; refusing an inner join.")
    daily = pd.concat([frames["ff5_daily"].drop(columns="RF"), frames["momentum_daily"]], axis=1)
    monthly = pd.concat([frames["ff5_monthly"].drop(columns="RF"), frames["momentum_monthly"]], axis=1)
    variance, counts = monthly_inputs(daily, monthly)
    metadata = {"provider": "dartmouth_us_published_factors", "source_scope": "dartmouth_us_ff5_and_momentum",
                "research_domain": "us_equity", "files": versions,
                "retrieved_utc": datetime.now(timezone.utc).isoformat(), "raw_data_retained": False,
                "download_bytes": sum(item["download_bytes"] for item in versions.values()),
                "first_month": str(monthly.index[0]), "last_month": str(monthly.index[-1]),
                "daily_count_min": int(counts.min()), "daily_count_max": int(counts.max()),
                "monthly_return_definition": "Official monthly series, not compounded daily long-short spreads.",
                "variance_definition": "Calendar-month variance of daily factor returns with ddof=1."}
    return monthly, variance, metadata
