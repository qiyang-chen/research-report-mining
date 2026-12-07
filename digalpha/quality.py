"""Descriptive data audits, kept separate from tradability and feature masks."""

import numpy as np
import pandas as pd

from .backtest import BacktestConfig
from .execution import ExecutionContext


def audit_panel(panel, config=None, *, stale_sessions=5, jump_threshold=0.5, detail_limit=20):
    """Flag observable problems without claiming to verify point-in-time provenance.

    Interior-gap detection uses hindsight within the requested audit slice. Audit
    findings never become automatic backtest filters or data repairs.
    """
    panel.validate()
    config = config or BacktestConfig()
    config.validate()
    if not 2 <= stale_sessions <= 252 or not 0 < jump_threshold <= 10 or not 1 <= detail_limit <= 100:
        raise ValueError("Invalid bounded data-audit parameters.")
    prices = panel.close.to_numpy(dtype=float)
    eligible = panel.eligible.to_numpy(dtype=bool)
    observed = np.isfinite(prices)
    count_eligible = int(eligible.sum())
    fields = {"total_return_close": observed,
              "dollar_volume": np.isfinite(panel.dollar_volume.to_numpy(dtype=float)),
              "market_cap": np.isfinite(panel.market_cap.to_numpy(dtype=float)),
              "sector": panel.sector.notna().to_numpy() & panel.sector.ne("").to_numpy()}
    field_quality = {}
    expected_optional = {"market_cap", "sector", "dollar_volume"} if config.universe_mode == "research_portfolio" else set()
    for name, finite in fields.items():
        missing = int((eligible & ~finite).sum())
        field_quality[name] = {"missing_while_eligible": missing,
                               "missing_fraction_while_eligible": missing / count_eligible if count_eligible else None,
                               "required_for_this_mode": name not in expected_optional}
    returns = panel.returns.to_numpy()
    paired = np.zeros_like(eligible)
    paired[1:] = eligible[1:] & eligible[:-1] & observed[1:] & observed[:-1]
    unchanged = paired & (returns == 0)
    run, longest, stale_counts = np.zeros(prices.shape[1], dtype=int), np.zeros(prices.shape[1], dtype=int), np.zeros(prices.shape[1], dtype=int)
    for day in unchanged:
        run = np.where(day, run + 1, 0)
        longest = np.maximum(longest, run)
        stale_counts += run >= stale_sessions
    past_observed = np.maximum.accumulate(observed, axis=0)
    future_observed = np.maximum.accumulate(observed[::-1], axis=0)[::-1]
    interior = (~observed) & past_observed & future_observed
    jumps = paired & (np.abs(returns) >= jump_threshold)
    turnover_in = int((eligible[1:] & ~eligible[:-1]).sum())
    turnover_out = int((~eligible[1:] & eligible[:-1]).sum())
    context = ExecutionContext(panel, config)
    usable = context.eligible.sum(axis=1)
    usable_after_warmup = usable[config.warmup:]
    issues = []
    for name, information in field_quality.items():
        if information["required_for_this_mode"] and information["missing_while_eligible"]:
            issues.append({"code": "MISSING_REQUIRED_FIELD", "field": name, "severity": "review",
                           "count": information["missing_while_eligible"]})
    if interior.any():
        issues.append({"code": "INTERIOR_PRICE_GAPS", "severity": "review", "count": int(interior.sum())})
    if (longest >= stale_sessions).any():
        issues.append({"code": "STALE_TOTAL_RETURN_PRICES", "severity": "review", "symbols": int((longest >= stale_sessions).sum())})
    if jumps.any():
        issues.append({"code": "LARGE_ADJUSTED_RETURN_JUMPS", "severity": "review", "count": int(jumps.sum())})
    if not len(usable_after_warmup) or (usable_after_warmup < 10).any():
        issues.append({"code": "INSUFFICIENT_INVESTABLE_CROSS_SECTION", "severity": "review",
                       "dates_after_warmup_below_ten": int((usable_after_warmup < 10).sum())})
    if turnover_in + turnover_out == 0:
        issues.append({"code": "UNCHANGING_UNIVERSE", "severity": "information",
                       "note": "Could be intentional, but point-in-time membership and survivorship cannot be verified from these fields alone."})
    if config.universe_mode == "research_portfolio":
        issues.append({"code": "RESEARCH_PORTFOLIOS_NOT_STOCKS", "severity": "information"})
    symbol_records = []
    for i, symbol in enumerate(panel.close.columns):
        observations = np.flatnonzero(observed[:, i])
        if interior[:, i].any() or longest[i] >= stale_sessions or jumps[:, i].any():
            symbol_records.append({"symbol": str(symbol), "interior_price_gaps": int(interior[:, i].sum()),
                                   "longest_unchanged_return_run": int(longest[i]), "large_jumps": int(jumps[:, i].sum()),
                                   "observed_dates": len(observations)})
    symbol_records.sort(key=lambda record: (-record["interior_price_gaps"], -record["longest_unchanged_return_run"], -record["large_jumps"], record["symbol"]))
    day_differences = np.diff(panel.close.index.to_numpy()).astype("timedelta64[D]").astype(int)
    return {
        "kind": "data_quality_audit", "provenance": panel.provenance, "universe_mode": config.universe_mode,
        "start": str(panel.close.index[0].date()), "end": str(panel.close.index[-1].date()),
        "dates": len(panel.close), "symbols": len(panel.close.columns),
        "eligible_observations": count_eligible, "field_quality": field_quality,
        "interior_price_gaps": int(interior.sum()), "large_return_jumps": int(jumps.sum()),
        "unchanged_return_fraction": float(unchanged.sum() / paired.sum()) if paired.any() else None,
        "longest_unchanged_return_run": int(longest.max()), "stale_run_observations": int(stale_counts.sum()),
        "universe_entries": turnover_in, "universe_exits": turnover_out,
        "largest_calendar_gap_days": int(day_differences.max()) if len(day_differences) else None,
        "investable_count_after_warmup": {"minimum": int(usable_after_warmup.min()) if len(usable_after_warmup) else None,
                                           "median": float(np.median(usable_after_warmup)) if len(usable_after_warmup) else None},
        "thresholds": {"stale_return_sessions": stale_sessions, "absolute_return_jump": jump_threshold},
        "issues": issues, "symbol_details": symbol_records[:detail_limit],
        "additional_flagged_symbols": max(0, len(symbol_records) - detail_limit),
        "limitations": ["No automatic repairs, forward filling or hindsight-based trading filters are applied.",
                        "Point-in-time universe, accounting/publication times, total-return adjustments and delistings require external provenance.",
                        "Flat prices and large returns are review clues, not proof of bad data.",
                        "Interior gaps are retrospective within this audit slice; do not use this hindsight mask as a feature."],
    }
