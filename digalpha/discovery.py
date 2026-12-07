"""Bounded, predeclared factor search using development data only for selection."""

from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd

from .backtest import BacktestConfig, run_segment
from .execution import ExecutionContext
from .factors import neutralize_many
from .data import prefix_panel
from .quality import audit_panel
from .statistics import max_stat_bootstrap, mean_confidence_interval


@dataclass(frozen=True)
class Candidate:
    family: str
    window: int
    skip: int = 0
    transform: str = "raw"

    @property
    def name(self):
        return f"{self.family}_{self.window}_{self.skip}_{self.transform}"

    @property
    def source(self):
        return {"momentum": "french_momentum", "reversal": "french_reversal",
                "beta": "aqr_bab", "amihud": "nyu_amihud"}[self.family]


def candidate_specs():
    specs = []
    for window, skip in ((126, 21), (252, 21), (252, 63)):
        specs.extend([Candidate("momentum", window, skip), Candidate("momentum", window, skip, "risk_neutral")])
    for window, skip in ((5, 0), (21, 0), (21, 1)):
        specs.extend([Candidate("reversal", window, skip), Candidate("reversal", window, skip, "neutral")])
    for family, windows in (("beta", (126, 252)), ("amihud", (21, 63))):
        for window in windows:
            specs.extend([Candidate(family, window), Candidate(family, window, transform="neutral")])
    return specs


def generate_candidates(panel):
    """Twenty fixed signal variants plus an equal-weight blend; no code generation."""
    specs = candidate_specs()
    if panel.close.size * (len(specs) + 1) * 8 > 128 * 1024**2:
        raise ValueError("Candidate matrices exceed the 128 MiB signal budget; supply a smaller in-memory slice.")
    p, r = panel.close, panel.returns
    market = panel.market_close.pct_change(fill_method=None)
    paired_market = pd.DataFrame({symbol: market.where(r[symbol].notna()) for symbol in r})
    volatility = r.rolling(63, min_periods=50).std().replace(0, np.nan)
    daily_illiquidity = r.abs() / panel.dollar_volume
    eligible = panel.eligible & p.notna()
    raw_cache, result, pending = {}, {}, {}
    for spec in specs:
        key = spec.family, spec.window, spec.skip
        if key not in raw_cache:
            if spec.family == "momentum":
                value = p.shift(spec.skip) / p.shift(spec.window) - 1
            elif spec.family == "reversal":
                value = -(p.shift(spec.skip) / p.shift(spec.window) - 1)
            elif spec.family == "beta":
                minimum = 200 if spec.window == 252 else 100
                value = -r.rolling(spec.window, min_periods=minimum).cov(market) / paired_market.rolling(spec.window, min_periods=minimum).var().replace(0, np.nan)
            else:
                value = daily_illiquidity.rolling(spec.window, min_periods=int(np.ceil(spec.window * 0.85))).mean() * 1e6
            raw_cache[key] = value.where(eligible).replace([np.inf, -np.inf], np.nan)
        value = raw_cache[key]
        if spec.transform == "raw":
            result[spec.name] = value
        else:
            if spec.transform == "risk_neutral":
                value = value / volatility
            elif spec.family == "amihud":
                value = np.log1p(value)
            pending[spec.name] = value
    result.update(neutralize_many(pending, panel.market_cap, panel.sector))
    components = ["momentum_252_21_risk_neutral", "reversal_21_1_neutral", "beta_252_0_neutral", "amihud_21_0_neutral"]
    ranks = [result[name].rank(axis=1, pct=True) - 0.5 for name in components]
    count = sum(value.notna().astype(int) for value in ranks)
    result["blend_fixed_equal"] = sum(value.fillna(0) for value in ranks) / count.where(count >= 3)
    definitions = {spec.name: {**asdict(spec), "source_id": spec.source, "status": "retained_for_research"} for spec in specs}
    definitions["blend_fixed_equal"] = {"family": "blend", "components": components, "status": "retained_for_research"}
    return result, definitions


def chronological_plan(n, config, folds=3, *, dates=None, holdout_start=None):
    if not 2 <= folds <= 5:
        raise ValueError("Use 2..5 chronological validation blocks.")
    split = config.warmup + int((n - config.warmup) * config.train_fraction)
    if holdout_start is not None:
        if dates is None:
            raise ValueError("Explicit holdout date requires the trading-date index.")
        split = int(dates.searchsorted(pd.Timestamp(holdout_start)))
        if split <= config.warmup or split >= n:
            raise ValueError("Holdout date lies outside the usable sample.")
    positions = list(range(config.warmup, n - config.horizon - 1, config.horizon))
    development = [t for t in positions if t + config.horizon + 1 < split]
    holdout = [t for t in positions if t >= split]
    # Initial history is reserved for calibration; each validation block is later
    # than its expanding training prefix. No coefficients are fitted in this grid.
    initial = max(3, len(development) // 4)
    blocks = [part.tolist() for part in np.array_split(development[initial:], folds)]
    if any(len(block) < 3 for block in blocks) or len(holdout) < 6:
        raise ValueError("Insufficient history for purged validation blocks and six holdout periods.")
    train_prefixes = [[t for t in development if t + config.horizon + 1 < block[0]] for block in blocks]
    return {"split": split, "development": development, "validation_blocks": blocks,
            "train_prefixes": train_prefixes, "holdout": holdout,
            "purged_boundary_windows": len(positions) - len(development) - len(holdout)}


def choose_candidate(development_records, minimum_periods=18):
    """This selector has no holdout argument or access to future-period records."""
    eligible = []
    for name, record in development_records.items():
        if record["active_periods"] < minimum_periods:
            continue
        sharpes = [value for value in record["fold_sharpes"] if value is not None]
        if len(sharpes) != len(record["fold_sharpes"]):
            continue
        score = float(np.median(sharpes) - 0.5 * np.std(sharpes))
        record["selection_score"] = score
        eligible.append((score, name))
    if not eligible:
        raise ValueError("No candidate has sufficient active development observations; no winner was fabricated.")
    return sorted(eligible, key=lambda item: (-item[0], item[1]))[0][1]


def run_discovery(panel, config=None, *, candidates=None, definitions=None,
                  folds=3, bootstrap_repeats=499, minimum_periods=18, holdout_start=None):
    config = config or BacktestConfig()
    config.validate()
    plan = chronological_plan(len(panel.close), config, folds, dates=panel.close.index, holdout_start=holdout_start)
    if candidates is None:
        candidates, definitions = generate_candidates(panel)
    if not candidates or len(candidates) > 64:
        raise ValueError("Use 1..64 predeclared candidate signals.")
    definitions = definitions or {name: {"status": "retained_for_research"} for name in candidates}
    context = ExecutionContext(panel, config)
    development, return_columns = {}, []
    for name, scores in candidates.items():
        runs = [run_segment(panel, scores, block, config, context) for block in plan["validation_blocks"]]
        periods = [period for result in runs for period in result["periods"]]
        development[name] = {
            "fold_sharpes": [result["metrics"]["sharpe_zero_rf"] for result in runs],
            "fold_metrics": [result["metrics"] for result in runs],
            "active_periods": sum(period["held_count"] > 0 for period in periods),
            "mean_net_return": float(np.mean([p["net_return"] for p in periods])),
            "selection_score": None, "status": "retained_for_research",
        }
        return_columns.append([period["net_return"] for period in periods])
    selected = choose_candidate(development, minimum_periods)
    multiple = max_stat_bootstrap(np.column_stack(return_columns), repeats=bootstrap_repeats)
    for index, name in enumerate(candidates):
        development[name]["familywise_p"] = multiple["familywise_p"][index]
    # Selection is frozen before any holdout outcome is computed.
    reference = "momentum_252_21_raw" if "momentum_252_21_raw" in candidates else next(iter(candidates))
    compared = list(dict.fromkeys([selected, reference]))
    holdout = {name: run_segment(panel, candidates[name], plan["holdout"], config, context) for name in compared}
    selected_returns = np.array([p["net_return"] for p in holdout[selected]["periods"]])
    reference_returns = np.array([p["net_return"] for p in holdout[reference]["periods"]])
    costs = {}
    for bps in (0, 10, 25, 50):
        stressed = replace(config, cost_bps=bps)
        costs[str(bps)] = run_segment(panel, candidates[selected], plan["holdout"], stressed)["metrics"]
    block_dates = [{"train_last_exit": context.sample(prefix[-1])["exit_date"] if prefix else None,
                    "validation_first_signal": context.dates[block[0]],
                    "validation_last_exit": context.sample(block[-1])["exit_date"], "observations": len(block)}
                   for prefix, block in zip(plan["train_prefixes"], plan["validation_blocks"])]
    flags = []
    if development[selected]["familywise_p"] > 0.05:
        flags.append("DEVELOPMENT_NOT_SIGNIFICANT_AFTER_MULTIPLE_TRIALS")
    if len(selected_returns) < 24:
        flags.append("SHORT_HOLDOUT")
    interval = mean_confidence_interval(selected_returns, repeats=bootstrap_repeats)
    if interval["low_95"] is None or interval["low_95"] <= 0:
        flags.append("HOLDOUT_MEAN_NOT_CLEARLY_POSITIVE")
    return {
        "kind": "factor_discovery_experiment", "data_kind": "synthetic" if panel.provenance.startswith("SYNTHETIC_ONLY") else config.universe_mode,
        "provenance": panel.provenance, "config": asdict(config), "candidate_count": len(candidates),
        "candidate_definitions": definitions, "development": development,
        "selected_using_development_only": selected, "predeclared_reference": reference,
        "selection_rule": "median validation-block net Sharpe minus 0.5 times its standard deviation; ties by ID",
        "split_date": context.dates[plan["split"]], "validation_blocks": block_dates,
        "purged_boundary_windows": plan["purged_boundary_windows"],
        "multiple_testing": {k: v for k, v in multiple.items() if k not in {"observed_t", "familywise_p"}},
        "holdout": holdout, "selected_holdout_mean_ci": interval,
        "paired_improvement_mean_ci": mean_confidence_interval(selected_returns - reference_returns, repeats=bootstrap_repeats),
        "selected_holdout_cost_sensitivity_bps": costs, "flags": flags,
        "development_data_audit": audit_panel(prefix_panel(panel, plan["split"]), config),
        "limitations": [
            "Candidate definitions, costs and selection rule are fixed before accessing holdout outcomes.",
            "Validation blocks reset to cash and liquidate independently; these boundaries add transaction costs.",
            "Max-t calibration covers this candidate set, not all past experiments or repeated reuse of holdout.",
            "Circular block resampling assumes approximately stable dependence; regime changes can invalidate inference.",
            "A selected research candidate is not a validated or deployable strategy; negative evidence is retained.",
        ],
    }
