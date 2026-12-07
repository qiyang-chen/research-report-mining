"""Predeclared calendar-month risk-management experiment, not stock-level alpha mining."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .factor_data import FACTORS, month_key
from .statistics import max_stat_bootstrap, paired_sharpe_intervals, simultaneous_mean_bands


@dataclass(frozen=True)
class VolatilityConfig:
    holdout_month: str = "2018-01"
    overlay_cost_bps: float = 10.0
    financing_spread_bps_annual: float = 50.0
    bootstrap_repeats: int = 999

    def validate(self):
        month_key(self.holdout_month)
        if not np.isfinite(self.overlay_cost_bps) or not 0 <= self.overlay_cost_bps <= 100:
            raise ValueError("Overlay cost must be 0..100 bps.")
        if not np.isfinite(self.financing_spread_bps_annual) or not 0 <= self.financing_spread_bps_annual <= 1000:
            raise ValueError("Financing spread must be 0..1000 bps annually.")
        if not 99 <= self.bootstrap_repeats <= 4999:
            raise ValueError("Use 99..4999 bootstrap repetitions.")


def overlay_specs():
    # Every member is declared before any outcome calculation. No holdout ranking.
    return {f"{factor}_{method}_lag{lag}": {"factor": factor, "power": power, "cap": cap,
            "lag_months": lag, "source_id": "nber_volatility_managed",
            "fidelity": "Train-only scale, current-vintage factors; capped/inverse-vol/delay methods are project variants."}
            for factor in FACTORS
            for method, power, cap in (("inverse_variance", 1.0, None),
                                       ("inverse_variance_cap2", 1.0, 2.0),
                                       ("inverse_vol_cap2", 0.5, 2.0))
            for lag in (1, 2)}


def validate_inputs(monthly, variance, config):
    config.validate()
    if not isinstance(monthly.index, pd.PeriodIndex) or monthly.index.freqstr != "M":
        raise ValueError("Expected calendar-month PeriodIndex.")
    if not len(monthly) or not monthly.index.equals(variance.index) or tuple(monthly.columns) != FACTORS or tuple(variance.columns) != FACTORS:
        raise ValueError("Factor returns and variances must align exactly.")
    if not monthly.index.equals(pd.period_range(monthly.index[0], monthly.index[-1], freq="M")):
        raise ValueError("Missing, duplicated or unordered month.")
    if not np.isfinite(monthly.to_numpy()).all() or not np.isfinite(variance.to_numpy()).all() or (variance <= 0).any().any():
        raise ValueError("Missing returns or nonpositive variance; no fill, deletion or floor.")
    boundary = month_key(config.holdout_month)
    dates = monthly.index[2:]  # Common warmup for both predeclared lag rules.
    train = dates < boundary
    if train.sum() < 120 or (~train).sum() < 24:
        raise ValueError("Need 120+ calibration months and 24+ holdout months after two warmup months.")
    return dates, train


def calibrated_weights(monthly, variance, config):
    """The normalization constant uses calibration returns only and never updates."""
    dates, train = validate_inputs(monthly, variance, config)
    definitions = overlay_specs()
    weights, normalizers = {}, {}
    for name, spec in definitions.items():
        raw = variance[spec["factor"]].shift(spec["lag_months"]).iloc[2:].to_numpy() ** (-spec["power"])
        base = monthly[spec["factor"]].iloc[2:].to_numpy()
        target_sd = base[train].std(ddof=1)
        raw_sd = (base[train] * raw[train]).std(ddof=1)
        if min(target_sd, raw_sd) <= 1e-12 or not np.isfinite(raw_sd):
            raise ValueError("Degenerate training variation prevents normalization.")
        constant = float(target_sd / raw_sd)
        values = constant * raw
        if spec["cap"] is not None:
            values = np.minimum(values, spec["cap"])
        if not np.isfinite(values).all():
            raise ValueError("Unbounded scaling produced nonfinite weights.")
        weights[name] = values
        normalizers[name] = constant
    return dates, train, weights, normalizers


def overlay_return_series(base, weights, cost_bps, spread_bps):
    """Research cost proxy; factor constituents and implementable trades are unknown.

    |delta target multiplier|, including initial/final exposure, is NOT exact
    traded notional. Financing above 1x is a scenario proxy, not a borrow model.
    """
    base, weights = np.asarray(base, dtype=float), np.asarray(weights, dtype=float)
    if base.ndim != 1 or base.shape != weights.shape or not len(base) or not np.isfinite(base).all() or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Invalid overlay returns/weights.")
    if not np.isfinite([cost_bps, spread_bps]).all() or min(cost_bps, spread_bps) < 0:
        raise ValueError("Invalid cost scenario.")
    changes = np.abs(np.diff(np.r_[0.0, weights]))
    changes[-1] += weights[-1]
    financing = np.maximum(weights - 1.0, 0.0) * spread_bps / 10000 / 12
    gross = weights * base
    adjusted = gross - changes * cost_bps / 10000 - financing
    return gross, adjusted, changes, financing


def excess_metrics(values):
    """No geometric NAV for published excess/zero-investment factor spreads."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Complete monthly excess-return observations are required.")
    sd = float(values.std(ddof=1))
    return {"months": len(values), "annualized_mean_excess_return": float(values.mean() * 12),
            "annualized_volatility": sd * np.sqrt(12),
            "excess_sharpe": float(values.mean() / sd * np.sqrt(12)) if sd > 1e-12 else None,
            "worst_month": float(values.min())}


def run_volatility_study(monthly, variance, config=VolatilityConfig()):
    dates, train, weights, constants = calibrated_weights(monthly, variance, config)
    holdout = ~train
    definitions = overlay_specs()
    results, managed_columns, base_columns = {}, [], []
    reference_results = {}
    for factor in FACTORS:
        base = monthly[factor].iloc[2:].to_numpy()[holdout]
        gross, adjusted, _, _ = overlay_return_series(base, np.ones(len(base)), config.overlay_cost_bps, config.financing_spread_bps_annual)
        reference_results[factor] = {"gross": excess_metrics(gross), "cost_proxy_adjusted": excess_metrics(adjusted)}
    for name, spec in definitions.items():
        base = monthly[spec["factor"]].iloc[2:].to_numpy()
        w = weights[name]
        gross, adjusted, changes, financing = overlay_return_series(base[holdout], w[holdout], config.overlay_cost_bps, config.financing_spread_bps_annual)
        baseline = overlay_return_series(base[holdout], np.ones(holdout.sum()), config.overlay_cost_bps, config.financing_spread_bps_annual)[1]
        training_gross = w[train] * base[train]
        managed_columns.append(adjusted)
        base_columns.append(baseline)
        sensitivity = {str(cost): excess_metrics(overlay_return_series(base[holdout], w[holdout], cost,
                                config.financing_spread_bps_annual)[1]) for cost in (0, 10, 25, 50)}
        results[name] = {"normalization_constant": constants[name], "calibration_gross_in_sample": excess_metrics(training_gross),
                         "holdout_gross": excess_metrics(gross), "holdout_cost_proxy_adjusted": excess_metrics(adjusted),
                         "mean_multiplier": float(w[holdout].mean()), "max_multiplier": float(w[holdout].max()),
                         "fraction_at_cap": float(np.mean(w[holdout] >= spec["cap"])) if spec["cap"] else None,
                         "mean_absolute_multiplier_change": float(changes.mean()),
                         "mean_monthly_financing_proxy": float(financing.mean()), "cost_sensitivity_bps": sensitivity,
                         "status": "retained_exploratory_not_validated"}
    managed, baseline = np.column_stack(managed_columns), np.column_stack(base_columns)
    sharpe = paired_sharpe_intervals(managed, baseline, repeats=config.bootstrap_repeats)
    improvements = managed - baseline
    means = simultaneous_mean_bands(improvements, repeats=config.bootstrap_repeats)
    pvalues = max_stat_bootstrap(improvements, repeats=config.bootstrap_repeats)
    names = list(definitions)
    for i, name in enumerate(names):
        results[name]["paired_sharpe_difference"] = sharpe["bands"][i]
        results[name]["paired_monthly_mean_difference_joint_band"] = means["bands"][i]
        results[name]["mean_improvement_familywise_p"] = pvalues["familywise_p"][i]
    positive = [name for name in names if results[name]["paired_sharpe_difference"]["simultaneous_low_95"] > 0]
    return {"kind": "volatility_managed_factor_study", "data_kind": "published_us_factor_returns",
            "config": asdict(config), "candidate_definitions": definitions,
            "primary_comparison": "Mkt-RF_inverse_variance_cap2_lag2", "candidate_count": len(names),
            "normalization": "c=std(base calibration returns)/std(base calibration returns * lagged_variance**(-power)); freeze c before holdout; cap afterward",
            "selection_rule": "No selection: retain all predeclared outcomes; primary comparison fixed before evaluation",
            "calibration_first_month": str(dates[train][0]), "calibration_last_month": str(dates[train][-1]),
            "holdout_first_month": str(dates[holdout][0]), "holdout_last_month": str(dates[holdout][-1]),
            "reference": reference_results, "comparisons": results,
            "inference": {"sharpe": {k: v for k, v in sharpe.items() if k != "bands"},
                          "mean": {k: v for k, v in means.items() if k != "bands"},
                          "mean_max_t": {k: v for k, v in pvalues.items() if k not in {"observed_t", "familywise_p"}}},
            "positive_joint_sharpe_comparisons": positive,
            "holdout_trace": {"months": [str(d) for d in dates[holdout]],
                              "adjusted_factor_returns": {name: managed[:, j].tolist() for j, name in enumerate(names)},
                              "multipliers": {name: values[holdout].tolist() for name, values in weights.items()}},
            "flags": ["EXPLORATORY_HISTORICAL_RESEARCH: no untouched prospective data",
                      "COSTS_ARE_PROXIES: constituent trading, drift and short financing are not observable",
                      "UNBOUNDED_VARIANT_IS_RESEARCH_ONLY: inspect multipliers and worst months"],
            "limitations": [
                "Published factor returns are not directly tradable stock portfolios; this experiment evaluates a risk overlay, not a new stock-selection alpha.",
                "Official current-vintage monthly returns and daily variance can contain historical revisions. Publication latency is not reconstructed.",
                "Lag 1 uses the previous calendar month under a paper-style month-boundary assumption. Lag 2 adds a full month of delay but does not prove actual publication availability.",
                "Training statistics use an in-sample estimated scale; only holdout weights have a scale fixed using strictly earlier returns. Caps change risk matching.",
                "Cost scenarios charge changes in target multipliers, not exact security turnover; underlying factor implementation costs are unknown. Financing spread is only a sensitivity proxy.",
                "Excess returns/spreads have no specified cash collateral portfolio, so no investable CAGR, NAV or drawdown is presented.",
                "Joint intervals cover this predeclared family only. Stationarity and block-length assumptions, source revisions and repeated studies limit inference.",
                "Higher average returns can reflect different exposure. Paired Sharpe differences are also reported; they do not establish economic alpha or capacity."]}
