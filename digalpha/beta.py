"""Paper-informed beta estimators and rank/BAB weights; original OLS proxy retained."""

import numpy as np
import pandas as pd
from pandas.api.indexers import BaseIndexer

from .metrics import average_ranks


class CalendarYears(BaseIndexer):
    """Trailing (date - calendar years, date] windows, including leap years."""
    def __init__(self, dates, years):
        super().__init__()
        self.starts = dates.searchsorted(dates - pd.DateOffset(years=years), side="right")

    def get_window_bounds(self, num_values=0, min_periods=None, center=None, closed=None, step=None):
        if num_values != len(self.starts) or center or closed is not None or step is not None:
            raise ValueError("CalendarYears supports right-aligned default windows only.")
        return self.starts.astype(np.int64), np.arange(1, num_values + 1, dtype=np.int64)


def estimate_betas(panel):
    """Separate one-year log volatility and five-year three-day log correlation.

    Correlation endpoints are causal trailing three-day sums, never future-ended
    sums. Require 120 daily volatility observations and 750 paired three-day
    observations. Missing return gaps are not interpolated.
    """
    panel.validate()
    if panel.close.size > 2_000_000:
        raise ValueError("Beta panel exceeds the two-million-cell memory bound.")
    r = panel.returns
    market = panel.market_close.pct_change(fill_method=None)
    paired_market = pd.DataFrame({name: market.where(r[name].notna()) for name in r})
    ols = r.rolling(252, min_periods=200).cov(market) / paired_market.rolling(252, min_periods=200).var().replace(0, np.nan)
    logs, market_logs = np.log1p(r), np.log1p(market)
    one_year, five_year = CalendarYears(r.index, 1), CalendarYears(r.index, 5)
    stock_vol = logs.rolling(one_year, min_periods=120).std()
    market_vol = market_logs.rolling(one_year, min_periods=120).std().replace(0, np.nan)
    three_day = logs.rolling(3, min_periods=3).sum()
    market_three = market_logs.rolling(3, min_periods=3).sum()
    correlation = three_day.rolling(five_year, min_periods=750).corr(market_three)
    separated = correlation.mul(stock_vol).div(market_vol, axis=0)
    valid = panel.eligible & panel.close.notna()
    result = {"ols_252": ols, "ols_252_shrunk": 0.6 * ols + 0.4,
              "separated_calendar": separated, "separated_calendar_shrunk": 0.6 * separated + 0.4}
    return {name: frame.where(valid).replace([np.inf, -np.inf], np.nan) for name, frame in result.items()}


def beta_weights(beta, construction="rank", gross_cap=None):
    """Centered-rank legs, with optional ex-ante beta matching and uniform cap.

    Invalid/nonpositive leg beta makes scaling undefined and stops the study;
    it never silently floors a denominator or changes a side's direction.
    """
    beta = np.asarray(beta, dtype=float)
    if beta.ndim != 1 or construction not in {"rank", "bab"}:
        raise ValueError("Expected a beta vector and rank/bab construction.")
    if gross_cap is not None and (not np.isfinite(gross_cap) or gross_cap <= 0):
        raise ValueError("Gross cap must be finite and positive.")
    valid = np.isfinite(beta)
    if valid.sum() < 10:
        raise ValueError("Need at least ten eligible finite betas; do not hide unavailable periods in cash.")
    ranks = average_ranks(beta[valid])
    centered = ranks - ranks.mean()
    lower, higher = np.maximum(-centered, 0), np.maximum(centered, 0)
    if min(lower.sum(), higher.sum()) == 0:
        raise ValueError("Constant betas cannot define the two legs.")
    lower, higher = lower / lower.sum(), higher / higher.sum()
    beta_l, beta_h = float(lower @ beta[valid]), float(higher @ beta[valid])
    if construction == "rank":
        values = 0.5 * (lower - higher)
    else:
        if min(beta_l, beta_h) <= 1e-8:
            raise ValueError("Nonpositive/near-zero leg beta cannot be inverted without redefining BAB.")
        values = lower / beta_l - higher / beta_h
    uncapped = float(np.abs(values).sum())
    multiplier = min(1.0, gross_cap / uncapped) if gross_cap is not None else 1.0
    weights = np.zeros(len(beta))
    weights[valid] = values * multiplier
    return weights, {"low_leg_beta": beta_l, "high_leg_beta": beta_h,
                     "estimated_portfolio_beta": float(weights[valid] @ beta[valid]),
                     "uncapped_gross": uncapped, "target_gross": float(np.abs(weights).sum()),
                     "target_net": float(weights.sum()), "cap_multiplier": multiplier,
                     "max_abs_asset_weight": float(np.abs(weights).max())}


def beta_study_specs():
    return {f"{estimator}_{construction}": {"estimator": estimator, "construction": method, "gross_cap": cap,
            "beta_definition": {"ols_window_sessions": 252, "ols_min_pairs": 200} if estimator.startswith('ols') else
                               {"volatility_calendar_years": 1, "volatility_min_observations": 120,
                                "correlation_calendar_years": 5, "correlation_min_paired_endpoints": 750,
                                "correlation_return_sessions": 3, "return_type": "total_return_logarithm"},
            "shrink_weight": 0.6 if estimator.endswith('shrunk') else 1.0, "shrink_target": 1.0,
            "source_id": "aqr_bab", "status": "retained_research",
            "fidelity": "Industry-portfolio experiment with delayed monthly execution, not the paper's individual-stock BAB universe."}
            for estimator in ("ols_252", "ols_252_shrunk", "separated_calendar", "separated_calendar_shrunk")
            for construction, method, cap in (("rank", "rank", None), ("bab", "bab", None), ("bab_cap2", "bab", 2.0))}
