"""Causal rolling ridge ensembles trained only on already-realized labels."""

from collections import deque

import numpy as np
import pandas as pd

from .execution import ExecutionContext
from .metrics import average_ranks


def lagged_ridge_signals(panel, features, config, *, penalties=(0.1, 1.0, 10.0),
                         train_periods=36, minimum_train_periods=12):
    """Fit cross-sectional rank labels with equal weight per historical date.

    Model inputs and penalties are predeclared. At signal close t, training labels
    must have an exit close <= t; the immediately preceding overlapping label is
    therefore excluded when necessary. Fixed online adaptation may use prior
    holdout labels after they become observable, never future holdout outcomes.
    """
    if not 1 <= len(features) <= 16 or not 3 <= minimum_train_periods <= train_periods <= 120:
        raise ValueError("Use 1..16 features and 3 <= minimum training periods <= window <= 120.")
    penalties = tuple(float(value) for value in penalties)
    if not penalties or len(penalties) > 8 or any(not np.isfinite(x) or x <= 0 for x in penalties):
        raise ValueError("Use 1..8 positive finite ridge penalties.")
    if len(set(penalties)) != len(penalties):
        raise ValueError("Ridge penalties must be unique.")
    for value in features.values():
        if not value.index.equals(panel.close.index) or not value.columns.equals(panel.close.columns):
            raise ValueError("Ensemble features must align with the panel.")
    context = ExecutionContext(panel, config)
    n, assets = panel.close.shape
    arrays = [frame.to_numpy(dtype=float) for frame in features.values()]
    positions = list(range(config.warmup, n, config.horizon))
    prepared = []
    for t in positions:
        raw = np.column_stack([array[t] for array in arrays])
        valid = context.eligible[t] & np.isfinite(raw).all(axis=1)
        x = np.full((assets, len(features) + 1), np.nan)
        if valid.sum() >= 10:
            for j in range(len(features)):
                ranks = average_ranks(raw[valid, j])
                x[valid, j] = (ranks - (len(ranks) + 1) / 2) / len(ranks)
            x[valid, -1] = 1.0
        label_end = t + config.horizon + 1
        sufficient = None
        if label_end < n and valid.sum() >= 10:
            labels = context.close[label_end] / context.close[t + 1] - 1
            paired = valid & np.isfinite(labels)
            if paired.sum() >= 10:
                ranks = average_ranks(labels[paired])
                y = (ranks - (len(ranks) + 1) / 2) / len(ranks)
                train_x = x[paired]
                sufficient = (train_x.T @ train_x / paired.sum(), train_x.T @ y / paired.sum())
        prepared.append({"position": t, "label_end": label_end, "x": x,
                         "valid": valid & np.isfinite(x).all(axis=1), "statistics": sufficient})
    names = {penalty: f"ridge_rank_alpha_{penalty:g}" for penalty in penalties}
    output = {name: np.full((n, assets), np.nan) for name in names.values()}
    traces = {name: [] for name in names.values()}
    available, cursor = deque(), 0
    gram = np.zeros((len(features) + 1, len(features) + 1))
    target = np.zeros(len(features) + 1)
    for current in prepared:
        while cursor < len(prepared) and prepared[cursor]["label_end"] <= current["position"]:
            record = prepared[cursor]
            cursor += 1
            if record["statistics"] is not None:
                available.append(record)
                gram += record["statistics"][0]
                target += record["statistics"][1]
                if len(available) > train_periods:
                    expired = available.popleft()
                    gram -= expired["statistics"][0]
                    target -= expired["statistics"][1]
        if len(available) < minimum_train_periods or current["valid"].sum() < 10:
            continue
        valid = current["valid"]
        for penalty, name in names.items():
            regularizer = np.eye(len(features) + 1) * penalty
            regularizer[-1, -1] = 0  # Intercept is unpenalized.
            coefficients = np.linalg.solve(gram + regularizer, target)
            output[name][current["position"], valid] = current["x"][valid] @ coefficients
            traces[name].append({"signal_date": context.dates[current["position"]],
                                 "last_training_exit": context.dates[available[-1]["label_end"]],
                                 "training_periods": len(available), "coefficients": coefficients.tolist()})
    frames = {name: pd.DataFrame(values, index=panel.close.index, columns=panel.close.columns) for name, values in output.items()}
    definitions = {name: {"family": "rolling_ridge_rank", "features": list(features), "penalty": penalty,
                          "train_periods": train_periods, "minimum_train_periods": minimum_train_periods,
                          "date_weighting": "Equal weight per realized training date; squared rank loss plus ridge penalty",
                          "status": "retained_for_research", "fit_trace": traces[name]}
                   for penalty, name in names.items()}
    return frames, definitions


def add_learned_blend(panel, candidates, definitions, config):
    if panel.close.size * (len(candidates) + 3) * 8 > 128 * 1024**2:
        raise ValueError("Including learned candidates exceeds the 128 MiB signal budget.")
    if config.universe_mode == "stock":
        names = ["momentum_252_21_risk_neutral", "reversal_21_1_neutral", "beta_252_0_neutral", "amihud_21_0_neutral"]
    else:
        names = ["momentum_126_21_raw", "momentum_252_21_vol_scaled", "reversal_21_0_raw", "reversal_63_1_vol_scaled"]
    missing = set(names) - set(candidates)
    if missing:
        raise ValueError(f"Missing predeclared ensemble inputs: {sorted(missing)}")
    learned, cards = lagged_ridge_signals(panel, {name: candidates[name] for name in names}, config)
    return {**candidates, **learned}, {**definitions, **cards}
