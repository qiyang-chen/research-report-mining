"""Small, official U.S. industry-portfolio experiments; never masquerade as stocks."""

import hashlib
import io
import zipfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .data import Panel
from .network import request_bytes
from .source_csv import bounded_lines, numeric_block
from .return_source import NativeReturns


INDUSTRY_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/12_Industry_Portfolios_Daily_CSV.zip"
INDUSTRY_METHOD = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_12_ind_port.html"
INDUSTRY_SOURCES = {
    12: (INDUSTRY_URL, INDUSTRY_METHOD, 2 * 1024**2, 8 * 1024**2),
    49: ('https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip',
         'https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html',
         8 * 1024**2, 32 * 1024**2),
}


def industry_request(start, end, portfolio_count):
    if type(portfolio_count) is not int or portfolio_count not in INDUSTRY_SOURCES:
        raise ValueError('Use one of the allowlisted 12 or 49 industry universes.')
    first, last = pd.Timestamp(start), pd.Timestamp(end) if end else pd.Timestamp('2200-12-31')
    if any(pd.isna(d) or d.tz is not None or d != d.normalize() for d in (first, last)) or first > last:
        raise ValueError('Use ordered timezone-naive daily source boundaries.')
    return first.strftime('%Y%m%d'), last.strftime('%Y%m%d'), INDUSTRY_SOURCES[portfolio_count]


def parse_industry_zip(payload, start="1990-01-01", end=None, *, portfolio_count=12):
    """Stream only the value-weighted daily block; never extract the archive to disk."""
    first, last, (_, _, compressed_limit, member_limit) = industry_request(start, end, portfolio_count)
    if len(payload) > compressed_limit:
        raise ValueError('Industry ZIP exceeds its in-memory compressed limit.')
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        files = [item for item in archive.infolist() if item.filename.lower().endswith(".csv")]
        if len(files) != 1 or files[0].file_size > member_limit:
            raise ValueError("Unexpected or oversized industry archive.")
        header, in_section = None, False
        with archive.open(files[0]) as member:
            lines = bounded_lines(member, max_bytes=member_limit)
            for line in lines:
                if "Average Value Weighted Returns -- Daily" in line:
                    in_section = True
                    continue
                if not in_section:
                    continue
                if line.startswith(','):
                    header = tuple(x.strip() for x in line.split(',')[1:])
                    break
            if header is None or len(header) != portfolio_count:
                raise ValueError('Industry header has an unexpected portfolio count or section.')
            frame = numeric_block(lines, header, key_width=8, first_key=first, last_key=last)
    if not np.isfinite(frame.to_numpy()).all() or (frame <= -1).any().any():
        raise ValueError("Incomplete or invalid industry returns in the selected slice.")
    return frame


def fetch_industry_panel(start="1990-01-01", end=None, *, portfolio_count=12, return_basis='source'):
    if return_basis not in {'source', 'price'}:
        raise ValueError('Use source or price as the explicit daily return basis.')
    _, _, (url, method, compressed_limit, _) = industry_request(start, end, portfolio_count)
    payload = request_bytes(url, max_bytes=compressed_limit)
    returns = parse_industry_zip(payload, start, end, portfolio_count=portfolio_count)
    prices = (1 + returns).cumprod() * 100
    missing = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    sectors = pd.DataFrame(None, index=prices.index, columns=prices.columns, dtype=object)
    panel = Panel(prices, missing.copy(), (1 + returns.mean(axis=1)).cumprod() * 100,
                  missing.copy(), sectors, pd.DataFrame(True, index=prices.index, columns=prices.columns),
                  f"PUBLIC_US_INDUSTRY: Dartmouth {portfolio_count} value-weighted U.S. industry research portfolios",
                  native_returns=NativeReturns.bind(prices, returns) if return_basis == 'source' else None).validate()
    metadata = {"url": url, "method_url": method,
                "sha256": hashlib.sha256(payload).hexdigest(), "download_bytes": len(payload),
                "retrieved_utc": datetime.now(timezone.utc).isoformat(), "raw_data_retained": False,
                "start": str(returns.index[0].date()), "end": str(returns.index[-1].date()),
                "rows": len(returns), "portfolios": portfolio_count,
                'return_representation': panel.native_returns.describe() if panel.native_returns else
                                         {'basis': 'price_pct_change', 'first_observation': 'missing_rebased', 'native_bytes_in_memory': 0, 'raw_data_persisted': False},
                "reader": {'numeric_chunk_rows': 2048, 'maximum_selected_cells': 2_000_000,
                           'whole_selected_text_retained': False, 'raw_archive_extracted': False},
                "limitations": ["Industry research portfolios are not individual stocks or directly tradable instruments.",
                                "No market-cap, dollar-volume or stock-industry fields are invented; those diagnostics are unavailable.",
                                "The benchmark price is an equal-weight industry-return proxy, not a broad market index.",
                                "Historical source returns may be revised; this is a current-vintage retrospective experiment."]}
    return panel, metadata


def industry_candidates(panel):
    """Four momentum horizons and three reversal horizons, raw and volatility-scaled."""
    p = panel.close
    vol = panel.returns.rolling(63, min_periods=50).std().replace(0, np.nan)
    signals, definitions = {}, {}
    for family, windows in (("momentum", ((126, 21), (252, 21), (252, 63), (504, 21))),
                            ("reversal", ((5, 0), (21, 0), (63, 1)))):
        for window, skip in windows:
            raw = p.shift(skip) / p.shift(window) - 1
            if family == "reversal":
                raw = -raw
            for transform in ("raw", "vol_scaled"):
                name = f"{family}_{window}_{skip}_{transform}"
                signals[name] = raw if transform == "raw" else raw / vol
                definitions[name] = {"family": family, "window": window, "skip": skip, "transform": transform,
                                     "source_id": "french_momentum" if family == "momentum" else "french_reversal",
                                     "fidelity": "Project cross-industry hypothesis; not replication of the source's stock portfolios.",
                                     "status": "retained_for_research"}
    return signals, definitions
