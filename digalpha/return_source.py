"""Immutable in-memory source returns, bound to the exact prices they accompany."""

from dataclasses import dataclass, field
import hashlib

import numpy as np
import pandas as pd


def _price_digest(close, order):
    # Each binding fixes its byte order once. Later layout changes still compare
    # the same values; the usual unmodified layout does not need rearrangement.
    values = close.to_numpy(dtype=np.float64).ravel(order=order)
    return hashlib.sha256(memoryview(values).cast('B')).hexdigest()


@dataclass(frozen=True)
class NativeReturns:
    """No mutable cached arrays: reads verify prices, then return an independent frame.

    The bytes stay in RAM and are never a disk cache. Date/column labels are
    separately matched; the price digest detects in-place DataFrame edits too.
    """
    _payload: bytes = field(repr=False)
    _index: pd.DatetimeIndex = field(repr=False)
    _columns: pd.Index = field(repr=False)
    _price_sha256: str
    _price_order: str
    values_sha256: str

    @classmethod
    def bind(cls, close, published):
        if not isinstance(published, pd.DataFrame) or not published.index.equals(close.index) or not published.columns.equals(close.columns):
            raise ValueError('Published returns must align exactly with their price panel.')
        if close.empty or close.size > 2_000_000:
            raise ValueError('Native returns require 1..2,000,000 price cells.')
        values = published.to_numpy(dtype=np.float64, copy=True)
        prices = close.to_numpy(dtype=np.float64)
        if not np.isfinite(prices).all() or (prices <= 0).any() or np.isinf(values).any() or not np.isfinite(values[1:]).all() or (values[np.isfinite(values)] <= -1).any():
            raise ValueError('Native binding requires complete positive prices and valid source daily returns.')
        reconstructed = close.pct_change(fill_method=None).to_numpy()
        if not np.allclose(reconstructed[1:], values[1:], rtol=1e-12, atol=1e-14):
            raise ValueError('Published returns disagree with the supplied price path.')
        # The first source return precedes the first observed close and is rebased away.
        values[0] = np.nan
        payload = np.ascontiguousarray(values).tobytes()
        order = 'F' if prices.flags.f_contiguous and not prices.flags.c_contiguous else 'C'
        return cls(payload, close.index.copy(deep=True), close.columns.copy(deep=True),
                   _price_digest(close, order), order, hashlib.sha256(payload).hexdigest())

    def assert_matches(self, close):
        if not close.index.equals(self._index) or not close.columns.equals(self._columns) or _price_digest(close, self._price_order) != self._price_sha256:
            raise ValueError('Bound source returns no longer match close. Rebind validated source returns, or explicitly set native_returns=None for price-derived returns.')

    def read(self, close):
        self.assert_matches(close)
        values = np.frombuffer(self._payload, dtype=np.float64).reshape(close.shape).copy()
        return pd.DataFrame(values, index=close.index.copy(deep=True), columns=close.columns.copy(deep=True))

    def prefix(self, close, stop):
        self.assert_matches(close)
        if type(stop) is not int or not 0 < stop <= len(close):
            raise ValueError('Native return prefix must contain 1..N observations.')
        prices = close.iloc[:stop]
        payload = self._payload[:stop * len(close.columns) * np.dtype(np.float64).itemsize]
        return NativeReturns(payload, prices.index.copy(deep=True), prices.columns.copy(deep=True),
                             _price_digest(prices, self._price_order), self._price_order, hashlib.sha256(payload).hexdigest())

    def describe(self):
        return {'basis': 'parsed_source_daily_returns', 'first_observation': 'missing_rebased',
                'native_bytes_in_memory': len(self._payload), 'values_sha256': self.values_sha256,
                'price_fingerprint_order': self._price_order,
                'price_binding': 'exact_content_sha256_and_aligned_labels', 'raw_data_persisted': False}
