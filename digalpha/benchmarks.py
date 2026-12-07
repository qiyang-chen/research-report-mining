"""Read a small official U.S. factor-return file entirely in memory."""

import hashlib
import io
import re
import zipfile
from datetime import datetime, timezone

import pandas as pd

from .metrics import return_metrics
from .network import request_bytes


FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_CSV.zip"


def parse_french_zip(payload: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        csvs = [x for x in archive.infolist() if x.filename.lower().endswith(".csv")]
        if len(csvs) != 1 or csvs[0].file_size > 5 * 1024**2:
            raise ValueError("Unexpected or oversized French data archive.")
        text = archive.read(csvs[0]).decode("utf-8-sig")
    lines = text.splitlines()
    header = next((x.strip() for x in lines if "Mkt-RF" in x and "SMB" in x and "RMW" in x), None)
    rows = [x.strip() for x in lines if re.match(r"^\s*\d{6}\s*,", x)]
    if not header or not rows:
        raise ValueError("Monthly factor section was not found.")
    table = pd.read_csv(io.StringIO("\n".join([header, *rows])), index_col=0)
    table.columns = table.columns.str.strip()
    table.index = pd.to_datetime(table.index.astype(str), format="%Y%m")
    if table.index.has_duplicates or not table.index.is_monotonic_increasing:
        raise ValueError("Unexpected duplicate or unsorted monthly returns.")
    # French files use percentage units and specific missing-value sentinels.
    table = table.apply(pd.to_numeric, errors="raise").replace([-99.99, -999.0], float("nan")) / 100
    if table.isna().any().any():
        raise ValueError("Missing published factor returns; refusing to silently remove months.")
    return table


def fetch_benchmark() -> dict:
    payload = request_bytes(FRENCH_URL)
    frame = parse_french_zip(payload)
    return {
        "kind": "published_factor_series_check_not_stock_level_replication",
        "source": FRENCH_URL,
        "description": "Official U.S. Fama/French five-factor monthly returns; no stock-level discovery claim.",
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "download_bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
        "date_start": str(frame.index[0].date()), "date_end": str(frame.index[-1].date()),
        "metrics": {name: return_metrics(frame[name], 12) for name in frame.columns if name != "RF"},
        "limitations": ["Published factor returns have no implementation costs deducted here.",
                        "This check does not validate the project's individual-stock formulas or return estimates.",
                        "Source datasets can revise history; the downloaded archive hash identifies this vintage."],
    }
