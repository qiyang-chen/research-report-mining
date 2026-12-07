"""Predeclared simulation experiments for the multiple-trial inference layer."""

import math

import numpy as np

from .statistics import max_stat_bootstrap


def wilson_interval(successes, trials):
    if trials <= 0:
        raise ValueError("Need a positive trial count.")
    z, p = 1.959963984540054, successes / trials
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    radius = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def calibrate_inference(trials=60, bootstrap_repeats=199, seed=712):
    if not 10 <= trials <= 200:
        raise ValueError("Use 10..200 bounded simulation trials.")
    n, candidates = 120, 14
    rng = np.random.default_rng(seed)
    counts = {length: {"null_familywise_rejections": 0, "injected_signal_detections": 0} for length in (1, 3, 6)}
    for trial in range(trials):
        innovation = rng.normal(0, 0.01, (n + 50, candidates)) + rng.normal(0, 0.006, (n + 50, 1))
        correlated = np.zeros_like(innovation)
        for t in range(1, len(innovation)):
            correlated[t] = 0.35 * correlated[t - 1] + innovation[t]
        null = correlated[-n:]
        alternative = null.copy()
        alternative[:, 0] += 0.01
        for length in counts:
            kwargs = {"repeats": bootstrap_repeats, "block_length": length, "seed": seed + trial}
            null_test = max_stat_bootstrap(null, **kwargs)
            signal_test = max_stat_bootstrap(alternative, **kwargs)
            counts[length]["null_familywise_rejections"] += int(min(null_test["familywise_p"]) <= 0.05)
            counts[length]["injected_signal_detections"] += int(signal_test["familywise_p"][0] <= 0.05)
    results = {}
    for length, count in counts.items():
        results[str(length)] = {**count,
            "null_familywise_rejection_rate": count["null_familywise_rejections"] / trials,
            "null_rate_wilson_95": wilson_interval(count["null_familywise_rejections"], trials),
            "injected_signal_detection_rate": count["injected_signal_detections"] / trials,
            "detection_rate_wilson_95": wilson_interval(count["injected_signal_detections"], trials)}
    return {
        "kind": "inference_simulation_calibration", "trials": trials, "bootstrap_repeats": bootstrap_repeats,
        "seed": seed, "observations": n, "candidates": candidates,
        "design": "AR(1)=0.35; shared and idiosyncratic innovations; burn-in 50; fixed +0.01 alternative in candidate 0",
        "nominal_familywise_alpha": 0.05, "predeclared_block_lengths": [1, 3, 6], "results": results,
        "limitations": ["Simulation control experiment, not market alpha evidence.",
                        "Finite-trial rates have substantial uncertainty, reported with Wilson intervals.",
                        "This design does not establish calibration for all distributions or market regimes.",
                        "Block length 1 deliberately illustrates the impact of ignoring temporal dependence."],
    }
