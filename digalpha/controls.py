"""Predeclared synthetic ablation of execution controls; no alpha claim."""

from dataclasses import asdict

from .backtest import BacktestConfig, run_segment
from .data import synthetic_panel
from .factors import compute_factors


def compare_portfolio_controls(days=1260, assets=80, seed=7):
    panel = synthetic_panel(days, assets, seed)
    score = compute_factors(panel)["momentum_12_2"]
    positions = list(range(252, days - 22, 21))
    results = {}
    for method in ("quantile", "buffered_quantile", "neutral_rank"):
        config = BacktestConfig(cost_bps=25, portfolio_method=method, max_asset_weight=0.1)
        run = run_segment(panel, score, positions, config)
        results[method] = {"config": asdict(config), "metrics": run["metrics"]}
    return {"kind": "synthetic_portfolio_control_ablation", "data_kind": "synthetic",
            "case": {"days": days, "assets": assets, "seed": seed, "factor": "momentum_12_2"},
            "predeclared_methods": list(results), "results": results,
            "limitations": ["Synthetic engineering experiment; returns do not establish economic value.",
                            "Neutral-rank constraints hold at rebalancing; exposures can drift between rebalances.",
                            "A fixed retention buffer can reduce trading in some paths but need not improve returns.",
                            "A position cap can reduce gross exposure; compare exposure alongside performance."]}
