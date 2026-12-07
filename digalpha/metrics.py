"""Metrics for non-overlapping returns; overlapping IC is not IID."""

import math

import numpy as np
import pandas as pd


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Average ranks for a finite 1-D array, with deterministic tie handling."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Rank input must be a finite vector.")
    if not len(values):
        return values.copy()
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
    ends = np.r_[starts[1:], len(values)]
    result = np.empty(len(values), dtype=float)
    result[order] = np.repeat((starts + ends + 1) / 2, ends - starts)
    return result


def rank_ic_array(scores, labels, minimum=10) -> float | None:
    scores, labels = np.asarray(scores), np.asarray(labels)
    valid = np.isfinite(scores) & np.isfinite(labels)
    if np.count_nonzero(valid) < minimum:
        return None
    x, y = average_ranks(scores[valid]), average_ranks(labels[valid])
    x, y = x - x.mean(), y - y.mean()
    denominator = np.sqrt(np.dot(x, x) * np.dot(y, y))
    return float(np.dot(x, y) / denominator) if denominator > 0 else None


def rank_ic(scores: pd.Series, labels: pd.Series, minimum: int = 10) -> float | None:
    paired = pd.concat([scores, labels], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(paired) < minimum or paired.iloc[:, 0].nunique() < 2 or paired.iloc[:, 1].nunique() < 2:
        return None
    return float(paired.iloc[:, 0].rank().corr(paired.iloc[:, 1].rank()))


def return_metrics(returns, periods_per_year: float) -> dict:
    r = np.asarray(returns, dtype=float)
    if not np.isfinite(r).all():
        raise ValueError("Nonfinite period returns; missing observations cannot be silently removed.")
    if not len(r):
        return {"periods": 0, "annual_return": None, "annual_volatility": None,
                "sharpe_zero_rf": None, "max_drawdown": None, "total_return": None}
    if (r <= -1).any():
        raise ValueError("Portfolio bankruptcy: a period return is <= -100%.")
    equity = np.concatenate([[1.0], np.cumprod(1 + r)])
    sd = float(r.std(ddof=1)) if len(r) > 1 else 0.0
    return {
        "periods": int(len(r)),
        "annual_return": float(equity[-1] ** (periods_per_year / len(r)) - 1),
        "annual_volatility": sd * math.sqrt(periods_per_year),
        "sharpe_zero_rf": float(r.mean() / sd * math.sqrt(periods_per_year)) if sd > 1e-12 else None,
        "max_drawdown": float((equity / np.maximum.accumulate(equity) - 1).min()),
        "total_return": float(equity[-1] - 1),
    }
