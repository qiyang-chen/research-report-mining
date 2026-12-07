"""Causal signals and explicit research variants, not portfolio-factor replicas."""

import json
from importlib.resources import files

import numpy as np
import pandas as pd

from .data import Panel


def catalog() -> dict:
    return json.loads(files("digalpha").joinpath("catalog.json").read_text(encoding="utf-8"))


def neutralize(values: pd.DataFrame, cap: pd.DataFrame, sectors: pd.DataFrame) -> pd.DataFrame:
    """Same-date winsorization and OLS residuals on log(size) plus industry dummies.

    Requires point-in-time exposures supplied by the caller. Does not fabricate
    historical exposures from today's constituents or today's fundamentals.
    """
    return neutralize_many({"signal": values}, cap, sectors)["signal"]


def neutralize_many(values: dict[str, pd.DataFrame], cap: pd.DataFrame,
                    sectors: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Batch compatible regressions without changing the cross-sectional estimator.

    Signals sharing a day's valid-stock mask share the exposure design matrix and
    one least-squares solve. Missing-data masks are grouped, never imputed.
    """
    if not values:
        return {}
    if not cap.index.equals(sectors.index) or not cap.columns.equals(sectors.columns):
        raise ValueError("Sector and size panels must align exactly.")
    for value in values.values():
        if not value.index.equals(cap.index) or not value.columns.equals(cap.columns):
            raise ValueError("Signals and exposure panels must align exactly.")
    names = list(values)
    signals = [values[name].to_numpy(dtype=float) for name in names]
    caps = cap.to_numpy(dtype=float)
    codes = pd.factorize(sectors.to_numpy().ravel(), sort=False)[0].reshape(caps.shape)
    exposure_valid = np.isfinite(caps) & (caps > 0) & (codes >= 0)
    output = [np.full(caps.shape, np.nan) for _ in names]
    for t in range(len(cap)):
        groups = {}
        for k, signal in enumerate(signals):
            valid = exposure_valid[t] & np.isfinite(signal[t])
            if np.count_nonzero(valid) >= 10:
                key = np.packbits(valid).tobytes()
                if key not in groups:
                    groups[key] = (valid, [])
                groups[key][1].append(k)
        for valid, members in groups.values():
            size = np.log(caps[t, valid])
            size = (size - size.mean()) / max(size.std(), 1e-12)
            sectors_today = codes[t, valid]
            classes = np.unique(sectors_today)
            dummies = (sectors_today[:, None] == classes[None, 1:]).astype(float)
            x = np.column_stack([np.ones(len(size)), size, dummies])
            if len(size) <= x.shape[1] + 2:
                continue
            y = np.column_stack([signals[k][t, valid] for k in members])
            low, high = np.quantile(y, [0.02, 0.98], axis=0)
            y = np.clip(y, low, high)
            residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
            sd = residual.std(axis=0)
            for j, k in enumerate(members):
                if sd[j] > 1e-12:
                    output[k][t, valid] = residual[:, j] / sd[j]
    return {name: pd.DataFrame(output[k], index=cap.index, columns=cap.columns)
            for k, name in enumerate(names)}


def compute_factors(panel: Panel) -> dict[str, pd.DataFrame]:
    p, r = panel.close, panel.returns
    market = panel.market_close.pct_change(fill_method=None)
    # OLS covariance and market variance must use the same paired observations.
    paired_market = pd.DataFrame({symbol: market.where(r[symbol].notna()) for symbol in r})
    market_variance = paired_market.rolling(252, min_periods=200).var().replace(0, np.nan)
    beta = r.rolling(252, min_periods=200).cov(market) / market_variance
    volatility = r.rolling(63, min_periods=50).std().replace(0, np.nan)
    base = {
        "momentum_12_2": p.shift(21) / p.shift(252) - 1,
        "reversal_21": -(p / p.shift(21) - 1),
        "low_beta_252_proxy": -beta,
        "amihud_21": (r.abs() / panel.dollar_volume).rolling(21, min_periods=18).mean() * 1e6,
    }
    # Do not neutralize relative to securities outside the point-in-time universe.
    eligible = panel.eligible & p.notna()
    variants = {
        "momentum_vol_neutral": base["momentum_12_2"] / volatility,
        "reversal_skip1_neutral": -(p.shift(1) / p.shift(21) - 1),
        "low_beta_neutral": base["low_beta_252_proxy"],
        "amihud_neutral": np.log1p(base["amihud_21"]),
    }
    result = {name: value.where(eligible).replace([np.inf, -np.inf], np.nan) for name, value in base.items()}
    result.update(neutralize_many({name: value.where(eligible) for name, value in variants.items()},
                                 panel.market_cap, panel.sector))
    ranks = [result[name].rank(axis=1, pct=True) - 0.5 for name in variants]
    # Fixed equal weights; no fitting or choosing a sign after looking at returns.
    total = sum(x.fillna(0) for x in ranks)
    count = sum(x.notna().astype(int) for x in ranks)
    result["blend_equal_weight"] = (total / count.where(count >= 3)).where(eligible)
    return result
