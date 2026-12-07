"""Small in-memory panels. Prices must be total-return adjusted upstream."""

from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .return_source import NativeReturns


@dataclass
class Panel:
    close: pd.DataFrame
    dollar_volume: pd.DataFrame
    market_close: pd.Series
    market_cap: pd.DataFrame
    sector: pd.DataFrame
    eligible: pd.DataFrame
    provenance: str
    native_returns: NativeReturns | None = None

    @property
    def returns(self) -> pd.DataFrame:
        if self.native_returns is not None:
            return self.native_returns.read(self.close)
        return self.close.pct_change(fill_method=None)

    def validate(self) -> "Panel":
        if self.close.empty or len(self.close.columns) < 10:
            raise ValueError("Need at least 10 symbols and a nonempty trading-date panel.")
        if not isinstance(self.close.index, pd.DatetimeIndex) or self.close.index.hasnans:
            raise ValueError("Trading dates must be a DatetimeIndex without NaT values.")
        if self.close.index.tz is not None or not self.close.index.equals(self.close.index.normalize()):
            raise ValueError("Use timezone-naive daily exchange dates without intraday timestamps.")
        if self.close.index.has_duplicates or not self.close.index.is_monotonic_increasing:
            raise ValueError("Trading dates must be unique and sorted.")
        if self.close.columns.has_duplicates:
            raise ValueError("Symbols must be unique.")
        if self.close.columns.hasnans or any(isinstance(symbol, str) and not symbol.strip() for symbol in self.close.columns):
            raise ValueError("Symbols must not be null or blank.")
        for name in ("dollar_volume", "market_cap", "sector", "eligible"):
            value = getattr(self, name)
            if not value.index.equals(self.close.index) or not value.columns.equals(self.close.columns):
                raise ValueError(f"{name} must align exactly with close.")
        for name in ("close", "dollar_volume", "market_cap"):
            values = getattr(self, name).to_numpy(dtype=float)
            if np.isinf(values).any() or (values[np.isfinite(values)] <= 0).any():
                raise ValueError(f"{name} must be positive where present; use NaN for unavailable data.")
        if not self.market_close.index.equals(self.close.index):
            raise ValueError("Market series must align with trading dates.")
        if not np.isfinite(self.market_close).all() or (self.market_close <= 0).any():
            raise ValueError("Market total-return prices must be positive and complete.")
        if self.eligible.isna().any().any() or not all(t == bool for t in self.eligible.dtypes):
            raise ValueError("Eligibility must be explicit booleans.")
        if not self.provenance.strip():
            raise ValueError("Data provenance is required.")
        if self.native_returns is not None:
            if not isinstance(self.native_returns, NativeReturns):
                raise ValueError('Native return binding must be a NativeReturns snapshot.')
            self.native_returns.assert_matches(self.close)
        return self


def prefix_panel(panel: Panel, stop: int) -> Panel:
    """View a historical prefix without copying the complete price matrices."""
    if not isinstance(stop, (int, np.integer)) or not 0 < stop <= len(panel.close):
        raise ValueError("Panel prefix must contain 1..N trading dates.")
    names = ("close", "dollar_volume", "market_close", "market_cap", "sector", "eligible")
    native = panel.native_returns.prefix(panel.close, int(stop)) if panel.native_returns is not None else None
    return replace(panel, **{name: getattr(panel, name).iloc[:stop] for name in names}, native_returns=native)


def synthetic_panel(days: int = 1008, assets: int = 40, seed: int = 7) -> Panel:
    """Deterministic plumbing fixture, never evidence of a profitable factor."""
    if not 320 <= days <= 5000 or not 10 <= assets <= 300:
        raise ValueError("Demo supports 320..5000 days and 10..300 symbols.")
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=days)
    symbols = [f"SIM{i:03d}" for i in range(assets)]
    market = rng.normal(0.0002, 0.009, days)
    beta = rng.uniform(0.5, 1.6, assets)
    groups = np.arange(assets) % 5
    industry = rng.normal(0, 0.004, (days, 5))
    noise = rng.normal(0, rng.uniform(0.007, 0.022, assets), (days, assets))
    logret = market[:, None] * beta + industry[:, groups] + noise
    prices = 50 * np.exp(np.cumsum(logret, axis=0))
    shares = rng.uniform(2e7, 3e8, assets)
    make = lambda x: pd.DataFrame(x, index=dates, columns=symbols)
    return Panel(
        close=make(prices),
        dollar_volume=make(rng.lognormal(17, 0.6, (days, assets))),
        market_close=pd.Series(100 * np.exp(np.cumsum(market)), index=dates),
        market_cap=make(prices * shares),
        sector=make(np.tile([f"sector_{g}" for g in groups], (days, 1))),
        eligible=make(np.ones((days, assets), dtype=bool)),
        provenance=f"SYNTHETIC_ONLY seed={seed}; business-day fixture, not an exchange calendar",
    ).validate()


def read_panel_csv(path: Path, provenance: str, max_bytes: int = 32 * 1024**2, *,
                   start=None, end=None, symbols=None, chunksize=50_000) -> Panel:
    """Read an existing file without copying it or caching the panel."""
    filtered = start is not None or end is not None or symbols is not None
    if path.stat().st_size > max_bytes and not filtered:
        raise ValueError("CSV exceeds the 32 MiB input limit; supply a bounded date/universe slice.")
    if not 100 <= chunksize <= 100_000:
        raise ValueError("CSV chunk size must be between 100 and 100,000 rows.")
    required = {"date", "symbol", "total_return_close", "dollar_volume", "market_close",
                "market_cap", "sector", "eligible"}
    numeric = required - {"date", "symbol", "sector", "eligible"}
    missing_tokens = ["", "NA", "N/A", "NaN", "nan", "null", "None"]
    options = {"usecols": lambda name: name in required, "dtype": {"symbol": str, "sector": str},
               "keep_default_na": False,
               "na_values": {**{name: missing_tokens for name in numeric},
                             "date": ["", "NaT"], "symbol": [""], "sector": [""], "eligible": [""]}}
    # Large existing sources are scanned in chunks; only the selected slice is retained.
    # No source copy, converted cache or temporary data file is created here.
    if filtered:
        start_time = pd.Timestamp(start) if start is not None else None
        end_time = pd.Timestamp(end) if end is not None else None
        if start_time is not None and end_time is not None and start_time > end_time:
            raise ValueError("CSV start date must not be after end date.")
        selected_symbols = set(symbols) if symbols is not None else None
        if selected_symbols is not None and not selected_symbols:
            raise ValueError("Symbol selection must not be empty.")
        chunks, retained_bytes, retained_rows = [], 0, 0
        with pd.read_csv(path, chunksize=chunksize, **options) as reader:
            for chunk in reader:
                absent = required - set(chunk.columns)
                if absent:
                    raise ValueError(f"CSV missing columns: {sorted(absent)}")
                if selected_symbols is not None:
                    chunk = chunk.loc[chunk.symbol.isin(selected_symbols)]
                if chunk.empty:
                    continue
                chunk = chunk.copy()
                chunk["date"] = pd.to_datetime(chunk["date"], errors="raise")
                if start_time is not None:
                    chunk = chunk.loc[chunk.date >= start_time]
                if end_time is not None:
                    chunk = chunk.loc[chunk.date <= end_time]
                if chunk.empty:
                    continue
                retained_rows += len(chunk)
                retained_bytes += int(chunk.memory_usage(index=True, deep=True).sum())
                if retained_bytes > 64 * 1024**2 or retained_rows > 250_000:
                    raise ValueError("Selected CSV rows exceed 64 MiB or 250,000 rows; narrow the date/universe filter.")
                chunks.append(chunk)
        if not chunks:
            raise ValueError("No rows match the requested date/symbol slice.")
        df = pd.concat(chunks, ignore_index=True)
    else:
        # Project required columns during parsing, ignoring unrelated wide-source fields.
        df = pd.read_csv(path, **options)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    if df[["date", "symbol"]].isna().any().any() or df.duplicated(["date", "symbol"]).any():
        raise ValueError("Null or duplicate (date, symbol) keys.")
    if not df["date"].eq(df["date"].dt.normalize()).all():
        raise ValueError("Use daily dates without intraday timestamps.")
    if df.groupby("date")["market_close"].nunique(dropna=False).ne(1).any():
        raise ValueError("market_close must agree across symbols on each date.")
    labels = df["eligible"].astype(str).str.lower().map({"true": True, "false": False, "1": True, "0": False})
    if labels.isna().any():
        raise ValueError("eligible must contain true/false or 1/0.")
    df["eligible"] = labels
    if df["date"].nunique() * df["symbol"].nunique() > 2_000_000:
        raise ValueError("Dense panel would exceed 2 million cells; reduce the requested slice.")
    # Factorize keys once rather than repeating six expensive pivot operations.
    dates = pd.DatetimeIndex(df["date"].unique()).sort_values().rename("date")
    symbols = pd.Index(df["symbol"].unique()).sort_values().rename("symbol")
    row_index = dates.get_indexer(df["date"])
    column_index = symbols.get_indexer(df["symbol"])
    shape = (len(dates), len(symbols))
    def pivot(column):
        if column == "sector":
            values = np.full(shape, None, dtype=object)
        elif column == "eligible":
            values = np.zeros(shape, dtype=bool)
        else:
            values = np.full(shape, np.nan, dtype=float)
        values[row_index, column_index] = df[column].to_numpy()
        return pd.DataFrame(values, index=dates, columns=symbols)
    market = df.groupby("date", sort=True)["market_close"].first()
    return Panel(pivot("total_return_close"), pivot("dollar_volume"), market,
                 pivot("market_cap"), pivot("sector"),
                 pivot("eligible"), provenance).validate()


def panel_fingerprint(panel: Panel) -> str:
    """Fingerprint parsed content without reading the source file a second time.

    Includes field/column names, time index and values. Runtime pandas version is
    recorded separately because its row-hash representation can vary by version.
    """
    digest = hashlib.sha256()
    for name in ("close", "dollar_volume", "market_close", "market_cap", "sector", "eligible"):
        value = getattr(panel, name)
        columns = list(map(str, value.columns)) if isinstance(value, pd.DataFrame) else [name]
        digest.update(json.dumps([name, columns]).encode())
        digest.update(pd.util.hash_pandas_object(value, index=True).to_numpy(dtype=np.uint64).tobytes())
    if panel.native_returns is not None:
        panel.native_returns.assert_matches(panel.close)
        digest.update(b'native_returns:')
        digest.update(panel.native_returns.values_sha256.encode('ascii'))
    return digest.hexdigest()
