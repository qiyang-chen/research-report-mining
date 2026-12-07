"""Reusable read-only execution inputs and NumPy portfolio mechanics."""

import numpy as np
import pandas as pd

from .metrics import average_ranks


def weights_array(scores, quantile):
    scores = np.asarray(scores, dtype=float)
    weights = np.zeros(len(scores))
    valid = np.isfinite(scores)
    good = scores[valid]
    if len(good) < 10 or good.max() == good.min():
        return weights
    low, high = np.quantile(good, [quantile, 1 - quantile])
    if low >= high:
        return weights
    longs, shorts = valid & (scores >= high), valid & (scores <= low)
    weights[longs] = 0.5 / np.count_nonzero(longs)
    weights[shorts] = -0.5 / np.count_nonzero(shorts)
    return weights


def portfolio_weights(scores, sample, previous_drift, config):
    """Optional constraints and retention buffers use signal-time data only."""
    scores = np.asarray(scores, dtype=float)
    valid = np.isfinite(scores)
    if config.portfolio_method == "quantile":
        weights = weights_array(scores, config.quantile)
    elif config.portfolio_method == "buffered_quantile":
        weights = weights_array(scores, config.quantile)
        if np.abs(weights).sum() > 0:
            ranks = np.full(len(scores), np.nan)
            ranks[valid] = average_ranks(scores[valid]) / valid.sum()
            # Fixed 10-percentile exit buffer, capped below the midpoint.
            exit_quantile = min(config.quantile + 0.10, 0.49)
            longs = (weights > 0) | ((previous_drift > 0) & (ranks >= 1 - exit_quantile))
            shorts = (weights < 0) | ((previous_drift < 0) & (ranks <= exit_quantile))
            weights[:] = 0
            if longs.any() and shorts.any():
                weights[longs] = 0.5 / longs.sum()
                weights[shorts] = -0.5 / shorts.sum()
    else:
        valid &= np.isfinite(sample["logsize"]) & sample["sector_known"]
        weights = np.zeros(len(scores))
        if valid.sum() < 10:
            return weights
        ranks = average_ranks(scores[valid])
        ranks -= ranks.mean()
        sectors = sample["sector_codes"][valid]
        classes = np.unique(sectors)
        size = sample["logsize"][valid]
        size = (size - size.mean()) / max(size.std(), 1e-12)
        x = np.column_stack([np.ones(valid.sum()), size, sectors[:, None] == classes[None, 1:]])
        if valid.sum() <= x.shape[1] + 2:
            return weights
        residual = ranks - x @ np.linalg.lstsq(x, ranks, rcond=None)[0]
        gross = np.abs(residual).sum()
        if gross > 1e-10:
            weights[valid] = residual / gross
    if config.max_asset_weight is not None:
        largest = np.abs(weights).max()
        if largest > config.max_asset_weight:
            # Uniform scaling preserves net/size/industry constraints and leaves
            # unused risk budget in cash instead of silently violating the cap.
            weights *= config.max_asset_weight / largest
    return weights


class ExecutionContext:
    """Share eligibility, dates and forward-return calculations across candidates.

    Treat the supplied Panel as immutable for this context's lifetime. Future
    returns are stored only as labels/P&L inputs, never as eligibility features.
    """
    def __init__(self, panel, config):
        self.panel = panel
        self.config = config
        config.validate()
        self.close = panel.close.to_numpy(dtype=float)
        self.entry_eligible = panel.eligible.to_numpy(dtype=bool)
        self.eligible = self.entry_eligible & np.isfinite(self.close)
        if config.universe_mode == "stock":
            adv = panel.dollar_volume.rolling(21, min_periods=18).mean().to_numpy()
            self.eligible &= ((adv >= config.min_dollar_volume)
                              & (panel.market_cap.to_numpy() >= config.min_market_cap))
        self.caps = panel.market_cap.to_numpy(dtype=float)
        self.sectors = panel.sector.fillna("UNKNOWN").to_numpy()
        self.sector_known = panel.sector.notna().to_numpy()
        self.dates = [str(day.date()) for day in panel.close.index]
        self.samples = {}

    def sample(self, t):
        if not isinstance(t, (int, np.integer)) or t < 0 or t + self.config.horizon + 1 >= len(self.close):
            raise ValueError("Signal position lies outside the valid execution range.")
        if t not in self.samples:
            entry, end = t + 1, t + 1 + self.config.horizon
            with np.errstate(invalid="ignore", divide="ignore"):
                returns = self.close[end] / self.close[entry] - 1
                logsize = np.log(self.caps[t])
            finite = np.isfinite(logsize)
            sd = logsize[finite].std(ddof=1) if finite.sum() > 1 else 0
            size_z = np.zeros(len(logsize))
            if sd > 0:
                size_z[finite] = (logsize[finite] - logsize[finite].mean()) / sd
            codes = pd.factorize(self.sectors[t], sort=False)[0]
            self.samples[t] = {
                "returns": returns, "logsize": logsize, "size_z": size_z, "sector_codes": codes,
                "size_available": bool(finite.all()), "sector_available": bool(self.sector_known[t].all()),
                "sector_known": self.sector_known[t],
                "entry_eligible": self.entry_eligible[entry],
                "signal_date": self.dates[t], "entry_date": self.dates[entry], "exit_date": self.dates[end],
            }
        return self.samples[t]
