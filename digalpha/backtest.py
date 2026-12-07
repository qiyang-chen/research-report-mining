"""Close-to-close, non-overlapping, long/short research backtests."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .data import Panel
from .execution import ExecutionContext, portfolio_weights, weights_array
from .metrics import average_ranks, rank_ic_array, return_metrics


@dataclass(frozen=True)
class BacktestConfig:
    horizon: int = 21
    warmup: int = 252
    quantile: float = 0.2
    cost_bps: float = 10.0
    borrow_bps_annual: float = 100.0
    min_dollar_volume: float = 5_000_000.0
    min_market_cap: float = 500_000_000.0
    train_fraction: float = 0.7
    universe_mode: str = "stock"
    portfolio_method: str = "quantile"
    max_asset_weight: float | None = None

    def validate(self):
        if self.universe_mode not in {"stock", "research_portfolio"}:
            raise ValueError("Universe mode must be stock or research_portfolio.")
        if self.portfolio_method not in {"quantile", "buffered_quantile", "neutral_rank"}:
            raise ValueError("Unknown portfolio construction method.")
        if self.portfolio_method == "neutral_rank" and self.universe_mode != "stock":
            raise ValueError("neutral_rank requires observed point-in-time stock size and industry exposures.")
        if self.max_asset_weight is not None and (not np.isfinite(self.max_asset_weight) or not 0 < self.max_asset_weight <= 0.5):
            raise ValueError("Maximum absolute asset weight must lie in (0, 0.5].")
        if not 1 <= self.horizon <= 126 or self.warmup < 252:
            raise ValueError("horizon must be 1..126 sessions; warmup must be >=252.")
        if not 0 < self.quantile < 0.5 or not 0.5 <= self.train_fraction <= 0.9:
            raise ValueError("Invalid quantile or chronological split.")
        for value in (self.cost_bps, self.borrow_bps_annual, self.min_dollar_volume, self.min_market_cap):
            if not np.isfinite(value) or value < 0:
                raise ValueError("Costs and universe thresholds must be finite and nonnegative.")


def quantile_weights(scores: pd.Series, quantile: float = 0.2) -> pd.Series:
    """Total gross exposure 1: +0.5 long, -0.5 short; no arbitrary tie breaks."""
    return pd.Series(weights_array(scores.to_numpy(), quantile), index=scores.index)


def eligible_scores(panel: Panel, scores: pd.DataFrame, config: BacktestConfig) -> pd.DataFrame:
    mask = pd.DataFrame(ExecutionContext(panel, config).eligible, index=panel.close.index, columns=panel.close.columns)
    return scores.where(mask)


def run_segment(panel: Panel, scores: pd.DataFrame, positions: list[int], config: BacktestConfig,
                context: ExecutionContext | None = None) -> dict:
    """Each segment starts in cash, includes entry/exit costs, and fully liquidates.

    Signal at close t; execute at close t+1; hold through close t+1+h.
    Dollar notionals drift between rebalances. Costs apply to the full traded
    notional (not half-turnover). Financing/risk-free cash return is assumed zero.
    """
    if positions and any(b - a != config.horizon for a, b in zip(positions, positions[1:])):
        raise ValueError("Segment holding periods must be contiguous and non-overlapping.")
    if not scores.index.equals(panel.close.index) or not scores.columns.equals(panel.close.columns):
        raise ValueError("Factor and execution panel must align exactly.")
    context = context or ExecutionContext(panel, config)
    if context.panel is not panel or context.config != config:
        raise ValueError("Execution context belongs to a different panel/configuration.")
    score_values = scores.to_numpy(dtype=float)
    previous_drift = np.zeros(len(panel.close.columns))
    periods = []
    for sequence, t in enumerate(positions):
        sample = context.sample(t)
        signal = np.where(context.eligible[t], score_values[t], np.nan)
        weights = portfolio_weights(signal, sample, previous_drift, config)
        held = weights != 0
        asset_returns = sample["returns"]
        if not np.isfinite(asset_returns[held]).all():
            raise ValueError("A held security lacks an execution/exit price. Supply delisting/total-return data; "
                             "the engine will not silently drop it or fill its return with zero.")
        if not sample["entry_eligible"][held].all():
            raise ValueError("A selected security is ineligible at execution; explicit execution handling is required.")
        pnl_returns = np.where(held, asset_returns, 0.0)
        turnover = float(np.abs(weights - previous_drift).sum())
        gross = float((weights * pnl_returns).sum())
        transaction_cost = turnover * config.cost_bps / 10000
        borrow_cost = float(-np.minimum(weights, 0).sum()) * config.borrow_bps_annual / 10000 * config.horizon / 252
        ending_notional = weights * (1 + pnl_returns)
        if sequence == len(positions) - 1:
            # Liquidation measured in this period's starting NAV units.
            liquidation = float(np.abs(ending_notional).sum())
            turnover += liquidation
            transaction_cost += liquidation * config.cost_bps / 10000
        net = gross - transaction_cost - borrow_cost
        if net <= -1:
            raise ValueError("Portfolio bankruptcy; stop instead of reporting misleading metrics.")
        previous_drift = ending_notional / (1 + net)
        valid = np.isfinite(signal)
        known_sectors = sample["sector_known"][held].all()
        known_sizes = np.isfinite(sample["logsize"][held]).all()
        sector_exposure = np.abs(np.bincount(sample["sector_codes"], weights=weights)) if known_sectors else None
        ordered = np.full(len(signal), np.nan)
        if valid.any():
            ordered[valid] = average_ranks(signal[valid]) / valid.sum()
        group_returns = {}
        for q in range(5):
            in_group = (ordered > q / 5) & (ordered <= (q + 1) / 5)
            values = asset_returns[in_group]
            # Informational group means; never silently discard missing returns.
            group_returns[f"q{q + 1}"] = float(values.mean()) if len(values) and np.isfinite(values).all() else None
        periods.append({
            "signal_date": sample["signal_date"],
            "entry_date": sample["entry_date"],
            "exit_date": sample["exit_date"],
            "eligible_count": int(valid.sum()),
            "held_count": int(held.sum()),
            "ic_pairs": int((valid & np.isfinite(asset_returns)).sum()),
            "rank_ic": rank_ic_array(signal, asset_returns),
            "signal_size_rank_corr": rank_ic_array(signal, sample["logsize"]),
            "portfolio_size_exposure": float((weights * sample["size_z"]).sum()) if known_sizes else None,
            "max_abs_sector_exposure": float(sector_exposure.max()) if sector_exposure is not None else None,
            "gross_exposure": float(np.abs(weights).sum()), "net_exposure": float(weights.sum()),
            "max_abs_asset_weight": float(np.abs(weights).max()),
            "gross_return": gross, "net_return": net,
            "turnover": turnover, "transaction_cost": transaction_cost,
            "borrow_cost": borrow_cost, "quintile_forward_returns": group_returns,
        })
    values = [p["net_return"] for p in periods]
    metrics = return_metrics(values, 252 / config.horizon)
    ics = [p["rank_ic"] for p in periods if p["rank_ic"] is not None]
    ic_sd = np.std(ics, ddof=1) if len(ics) > 1 else 0
    size_corr = [p["signal_size_rank_corr"] for p in periods if p["signal_size_rank_corr"] is not None]
    metrics.update({
        "rank_ic_mean": float(np.mean(ics)) if ics else None,
        "ic_ir_unannualized": float(np.mean(ics) / ic_sd) if ic_sd > 1e-12 else None,
        "ic_observations": len(ics),
        "active_periods": sum(p["held_count"] > 0 for p in periods),
        "mean_turnover": float(np.mean([p["turnover"] for p in periods])) if periods else None,
        "mean_signal_size_rank_corr": float(np.mean(size_corr)) if size_corr else None,
        "max_abs_sector_exposure": max((p["max_abs_sector_exposure"] for p in periods if p["max_abs_sector_exposure"] is not None), default=None),
        "mean_gross_exposure": float(np.mean([p["gross_exposure"] for p in periods])) if periods else None,
        "max_abs_asset_weight": max((p["max_abs_asset_weight"] for p in periods), default=None),
        "max_abs_size_exposure": max((abs(p["portfolio_size_exposure"]) for p in periods if p["portfolio_size_exposure"] is not None), default=None),
    })
    return {"metrics": metrics, "periods": periods}


def evaluate(panel: Panel, factors: dict[str, pd.DataFrame], config: BacktestConfig) -> dict:
    config.validate()
    n = len(panel.close)
    if n < config.warmup + 4 * config.horizon + 2:
        raise ValueError("Not enough history for warmup plus chronological train/holdout windows.")
    split = config.warmup + int((n - config.warmup) * config.train_fraction)
    positions = list(range(config.warmup, n - config.horizon - 1, config.horizon))
    training = [t for t in positions if t + config.horizon + 1 < split]
    holdout = [t for t in positions if t >= split]
    if not training or not holdout:
        raise ValueError("The split leaves an empty train or holdout segment; supply more history.")
    results = {}
    context = ExecutionContext(panel, config)
    for name, values in factors.items():
        if not values.index.equals(panel.close.index) or not values.columns.equals(panel.close.columns):
            raise ValueError(f"Factor {name} does not align with the data panel.")
        results[name] = {
            "train": run_segment(panel, values, training, config, context),
            "holdout": run_segment(panel, values, holdout, config, context),
            "status": "retained_for_research",
        }
        metrics = results[name]["holdout"]["metrics"]
        flags = []
        if metrics["active_periods"] < 24:
            flags.append("SHORT_HOLDOUT: fewer than 24 active non-overlapping observations")
        if metrics["mean_signal_size_rank_corr"] is not None and abs(metrics["mean_signal_size_rank_corr"]) > 0.2:
            flags.append("SIZE_EXPOSURE: inspect whether size explains the signal")
        if metrics["max_abs_sector_exposure"] is not None and metrics["max_abs_sector_exposure"] > 0.15:
            flags.append("INDUSTRY_EXPOSURE: neutral scores do not imply neutral portfolio weights")
        if metrics["total_return"] is not None and metrics["total_return"] <= 0:
            flags.append("NONPOSITIVE_HOLDOUT: retain for diagnosis; do not flip sign using holdout")
        results[name]["flags"] = flags
    sampled = {name: value.iloc[positions].stack() for name, value in factors.items()}
    correlation = pd.DataFrame(sampled).corr(method="spearman").round(4)
    correlation = correlation.astype(object).where(correlation.notna(), None).to_dict()
    return {
        "kind": "synthetic_engineering_check" if panel.provenance.startswith("SYNTHETIC_ONLY") else "user_panel_research",
        "provenance": panel.provenance,
        "date_start": str(panel.close.index[0].date()), "date_end": str(panel.close.index[-1].date()),
        "symbols": len(panel.close.columns), "rows": int(panel.close.size),
        "split_date": str(panel.close.index[split].date()),
        "purged_boundary_windows": len(positions) - len(training) - len(holdout),
        "config": asdict(config), "factors": results,
        "pooled_sampled_rank_correlation": correlation,
        "limitations": [
            "Synthetic results validate plumbing only; no profitability or replication claim.",
            "Daily windows approximate calendar-month signals. Low-beta is an OLS proxy, not the BAB factor.",
            "Point-in-time membership, market caps, sectors, delistings and total returns are the data supplier's responsibility.",
            "No parameter search or trained model. Chronological holdout becomes research data once inspected.",
            "Borrow fee is a constant approximation; no locate failures, price impact, financing, taxes or short-sale constraints.",
            "Size/industry residualization applies to scores; quantile portfolio exposures are reported separately.",
            "Reported drawdown uses holding-period endpoints; intraperiod drawdown can be worse.",
        ],
    }
