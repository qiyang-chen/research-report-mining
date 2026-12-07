"""Development-only horizon, execution-delay, persistence and redundancy diagnostics."""

from dataclasses import asdict

import numpy as np
import pandas as pd

from .backtest import BacktestConfig
from .data import prefix_panel
from .execution import ExecutionContext
from .metrics import rank_ic_array
from .quality import audit_panel
from .statistics import mean_confidence_interval, simultaneous_mean_bands


def development_cutoff(panel, config, holdout_start=None):
    if holdout_start is None:
        cut = config.warmup + int((len(panel.close) - config.warmup) * config.train_fraction)
    else:
        cut = int(panel.close.index.searchsorted(pd.Timestamp(holdout_start)))
    if not config.warmup < cut < len(panel.close):
        raise ValueError("The development cutoff must follow warmup and precede the end of the panel.")
    return cut


def signal_diagnostics(panel, signals, config=None, *, holdout_start=None,
                       horizons=(1, 5, 21, 63), delays=(1, 5, 21), bootstrap_repeats=199):
    config = config or BacktestConfig()
    config.validate()
    horizons, delays = tuple(horizons), tuple(delays)
    if (not signals or len(signals) > 32 or not horizons or not delays
        or len(horizons) * len(delays) > 24 or any(not isinstance(x, int) or not 1 <= x <= 252 for x in (*horizons, *delays))):
        raise ValueError("Use 1..32 signals and at most 24 horizon/delay cells, each 1..252 sessions.")
    if len(set(horizons)) != len(horizons) or len(set(delays)) != len(delays):
        raise ValueError("Horizon and delay grids must not contain duplicates.")
    if not 99 <= bootstrap_repeats <= 4999:
        raise ValueError("Use 99..4999 bootstrap repetitions.")
    cut = development_cutoff(panel, config, holdout_start)
    for scores in signals.values():
        if not scores.index.equals(panel.close.index) or not scores.columns.equals(panel.close.columns):
            raise ValueError("Diagnostic signals must align exactly with the input panel.")
    # Use common signal dates, spaced far enough apart to avoid overlapping labels
    # within every individual cell. No future price at/after the holdout is read.
    available_span = cut - max(horizons) - max(delays) - config.warmup
    label_budget = 64 * 1024**2
    max_dates = min(2000, max(1, label_budget // (len(panel.close.columns) * len(horizons) * len(delays) * 8)))
    stride = max(max(horizons), int(np.ceil(max(0, available_span) / max_dates)))
    positions = list(range(config.warmup, cut - max(horizons) - max(delays), stride))
    if len(positions) < 6:
        raise ValueError("Need six common non-overlapping development observations; use more history or a smaller diagnostic grid.")
    prefix = prefix_panel(panel, cut)
    context = ExecutionContext(prefix, config)
    price = prefix.close.to_numpy()
    prepared = {name: scores.to_numpy()[:cut] for name, scores in signals.items()}
    cells = {(delay, horizon): [] for delay in delays for horizon in horizons}
    label_cache = {(delay, horizon): [price[t + delay + horizon] / price[t + delay] - 1 for t in positions]
                   for delay, horizon in cells}
    results = {}
    joint_columns, joint_locations = [], []
    persistence_lags = (1, 5, 21, 63)
    for name, values in prepared.items():
        masked = [np.where(context.eligible[t], values[t], np.nan) for t in positions]
        eligible_counts = [int(context.eligible[t].sum()) for t in positions]
        coverage = [np.isfinite(score).sum() / total if total else None for score, total in zip(masked, eligible_counts)]
        grid = []
        for delay, horizon in cells:
            pairs = [int((np.isfinite(score) & np.isfinite(labels)).sum())
                     for score, labels in zip(masked, label_cache[(delay, horizon)])]
            values_ic = [rank_ic_array(score, labels) for score, labels in zip(masked, label_cache[(delay, horizon)])]
            joint_columns.append([value if value is not None else np.nan for value in values_ic])
            joint_locations.append((name, len(grid)))
            finite_ic = [value for value in values_ic if value is not None]
            interval = mean_confidence_interval(finite_ic, repeats=bootstrap_repeats)
            grid.append({"entry_delay_sessions": delay, "holding_sessions": horizon,
                         "rank_ic_mean": interval["mean"], "rank_ic_mean_ci": interval,
                         "valid_dates": len(finite_ic), "mean_paired_assets": float(np.mean(pairs)),
                         "ic_positive_fraction": float(np.mean(np.asarray(finite_ic) > 0)) if finite_ic else None})
        persistence = {}
        for lag in persistence_lags:
            correlations = []
            for t, current in zip(positions, masked):
                if t >= lag:
                    past = np.where(context.eligible[t - lag], values[t - lag], np.nan)
                    correlation = rank_ic_array(current, past)
                    if correlation is not None:
                        correlations.append(correlation)
            persistence[str(lag)] = {"mean_rank_autocorrelation": float(np.mean(correlations)) if correlations else None,
                                     "valid_dates": len(correlations)}
        size_correlations = []
        for t, score in zip(positions, masked):
            with np.errstate(divide="ignore", invalid="ignore"):
                size = np.log(context.caps[t])
            correlation = rank_ic_array(score, size)
            if correlation is not None:
                size_correlations.append(correlation)
        results[name] = {"coverage_mean": float(np.mean([value for value in coverage if value is not None])) if any(x is not None for x in coverage) else None,
                         "size_rank_correlation_mean": float(np.mean(size_correlations)) if size_correlations else None,
                         "horizon_delay_grid": grid, "signal_persistence": persistence}
    joint = simultaneous_mean_bands(np.column_stack(joint_columns), repeats=bootstrap_repeats)
    for location, band in zip(joint_locations, joint["bands"]):
        name, index = location
        results[name]["horizon_delay_grid"][index]["simultaneous_grid_band"] = band
    pairs = []
    names = list(prepared)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            correlations = []
            for t in positions:
                a = np.where(context.eligible[t], prepared[left][t], np.nan)
                b = np.where(context.eligible[t], prepared[right][t], np.nan)
                value = rank_ic_array(a, b)
                if value is not None:
                    correlations.append(value)
            pairs.append({"left": left, "right": right,
                          "mean_cross_sectional_rank_correlation": float(np.mean(correlations)) if correlations else None,
                          "valid_dates": len(correlations)})
    last_exit = positions[-1] + max(delays) + max(horizons)
    return {
        "kind": "signal_diagnostics", "data_kind": "synthetic" if panel.provenance.startswith("SYNTHETIC_ONLY") else config.universe_mode,
        "provenance": panel.provenance, "config": asdict(config), "development_only": True,
        "holdout_start": str(panel.close.index[cut].date()),
        "last_label_exit": str(panel.close.index[last_exit].date()),
        "signal_dates": [str(panel.close.index[t].date()) for t in positions],
        "nonoverlapping_sample_stride": stride, "signals": results,
        "sampling_limits": {"maximum_signal_dates": max_dates, "label_cache_budget_bytes": label_budget},
        "simultaneous_grid_inference": {key: value for key, value in joint.items() if key != "bands"},
        "cross_signal_rank_correlations": pairs,
        "development_data_audit": audit_panel(prefix, config),
        "limitations": ["All label exits strictly precede the holdout boundary; no holdout outcomes are diagnosed.",
                        "Each grid cell uses non-overlapping labels on common signal dates. Serial dependence can remain.",
                        "Pointwise bands are separate from exploratory simultaneous bands covering the fully observed grid cells; incomplete cells are excluded explicitly.",
                        "Joint block-bootstrap calibration is approximate and does not cover repeated studies, unrecorded trials or nonstationary regimes.",
                        "IC is not net trading performance; different holding horizons are not interchangeable strategies.",
                        "Missing label pairs are counted explicitly; no factor direction or parameter is automatically changed.",
                        "Cross-signal correlations are averaged within-date correlations, not a pooled across-date statistic."],
    }
