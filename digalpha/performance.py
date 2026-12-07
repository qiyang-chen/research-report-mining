"""Repeatable CPU/I/O baseline. Temporary CSV is small and removed on exit."""

import argparse
import cProfile
import hashlib
import io
import json
import platform
import pstats
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import BacktestConfig, evaluate
from .data import read_panel_csv, synthetic_panel
from .factors import compute_factors
from .report import save_report
from .storage import BoundedStore


def implementation_digest() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def panel_to_long(panel):
    index = panel.close.index
    return pd.DataFrame({
        "date": np.repeat(index.to_numpy(), len(panel.close.columns)),
        "symbol": np.tile(panel.close.columns.to_numpy(), len(index)),
        "total_return_close": panel.close.to_numpy().ravel(),
        "dollar_volume": panel.dollar_volume.to_numpy().ravel(),
        "market_close": np.repeat(panel.market_close.to_numpy(), len(panel.close.columns)),
        "market_cap": panel.market_cap.to_numpy().ravel(),
        "sector": panel.sector.to_numpy().ravel(),
        "eligible": panel.eligible.to_numpy().ravel(),
    })


def benchmark_beta_ledger(repeats=3):
    """Same fixed targets: shared daily accounting versus one book per call."""
    from .beta_study import BetaStudyConfig, prepare_beta_targets
    from .ledger import simulate_monthly_books
    if not isinstance(repeats, int) or not 1 <= repeats <= 5:
        raise ValueError("Use 1..5 repetitions.")
    panel = synthetic_panel(2100, 40, 221)
    risk_free = pd.Series(0.0001, index=panel.close.index)
    before = time.perf_counter()
    entries, targets, _ = prepare_beta_targets(panel, BetaStudyConfig(holdout_start='2024-01-01'))
    estimation_seconds = time.perf_counter() - before
    batch_times, separate_times = [], []
    largest_difference = 0.0
    for repeat in range(repeats):
        before = time.perf_counter()
        batch = simulate_monthly_books(panel, risk_free, entries, targets)
        batch_times.append(time.perf_counter() - before)
        before = time.perf_counter()
        separate = {}
        for name, weights in targets.items():
            separate.update(simulate_monthly_books(panel, risk_free, entries, {name: weights}))
        separate_times.append(time.perf_counter() - before)
        for name in batch:
            for key, expected in separate[name]['metrics'].items():
                actual = batch[name]['metrics'][key]
                if actual is None or expected is None:
                    if actual is not expected:
                        raise RuntimeError('Batched ledger metric availability differs.')
                else:
                    largest_difference = max(largest_difference, abs(actual - expected))
            for left, right in zip(batch[name]['periods'], separate[name]['periods']):
                for key in ('net_return', 'excess_return', 'transaction_cost', 'stock_borrow_cost', 'financing_spread_cost', 'ending_nav'):
                    largest_difference = max(largest_difference, abs(left[key] - right[key]))
        if largest_difference > 1e-11:
            raise RuntimeError('Batched and separate ledgers differ beyond the benchmark tolerance.')
        print(json.dumps({'repeat': repeat + 1, 'batched_seconds': batch_times[-1], 'separate_seconds': separate_times[-1]}), flush=True)
    return {'kind': 'batched_ledger_performance', 'data_kind': 'synthetic', 'implementation_sha256': implementation_digest(),
            'case': {'days': 2100, 'assets': 40, 'seed': 221, 'books': len(targets), 'periods': len(entries)-1, 'repeats': repeats},
            'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__},
            'beta_and_target_preparation_seconds': estimation_seconds,
            'timings': {'batched': batch_times, 'separate': separate_times},
            'median_seconds': {'batched': statistics.median(batch_times), 'separate': statistics.median(separate_times)},
            'speedup': statistics.median(separate_times) / statistics.median(batch_times),
            'maximum_numeric_difference': largest_difference, 'raw_data_retained': False,
            'limitations': ['Synthetic timing/parity check, not market evidence. No raw file is generated.',
                            'Timing compares shared vectorized daily books with the same implementation called separately; this is not a comparison to the old endpoint backtest.']}


def benchmark_calendar_regression(assets=100, repeats=3):
    """Same monthly inputs and missingness: multiresponse vs per-asset FF3 OLS."""
    from .calendar_signals import _residual_volatility
    if not isinstance(assets, int) or not 10 <= assets <= 300 or not isinstance(repeats, int) or not 1 <= repeats <= 5:
        raise ValueError('Use 10..300 assets and 1..5 repetitions.')
    rng = np.random.default_rng(281)
    months, days = 120, 21
    x = rng.normal(0, 0.01, (months, days, 4)); x[:, :, 3] = 0.0001
    returns = rng.normal(0, 0.02, (months, days, assets))
    returns[:, :2, ::10] = np.nan  # A second observation-mask group, not just complete data.

    def scalar():
        result = np.full((months, assets), np.nan)
        for m in range(months):
            design = np.column_stack([np.ones(days), x[m, :, :3]])
            for j in range(assets):
                valid = np.isfinite(returns[m, :, j])
                y = returns[m, valid, j] - x[m, valid, 3]
                coef, _, rank, _ = np.linalg.lstsq(design[valid], y, rcond=None)
                if valid.sum() >= 15 and rank == 4:
                    sd = (y - design[valid] @ coef).std(ddof=1)
                    result[m, j] = -sd if sd >= 1e-12 else 0
        return result

    def batched():
        return np.asarray([_residual_volatility(returns[m], x[m], np.isfinite(returns[m]).sum(axis=0) >= 15) for m in range(months)])

    timings = {'batched': [], 'scalar': []}
    difference = 0.0
    for repeat in range(repeats):
        results = {}
        # Alternate order to reduce a fixed order bias; no external data or disk I/O.
        for name, func in ([('batched', batched), ('scalar', scalar)] if repeat % 2 == 0 else [('scalar', scalar), ('batched', batched)]):
            start = time.perf_counter(); results[name] = func()
            timings[name].append(time.perf_counter() - start)
        if not np.array_equal(np.isnan(results['batched']), np.isnan(results['scalar'])):
            raise RuntimeError('Monthly regression missingness differs.')
        difference = max(difference, float(np.nanmax(np.abs(results['batched'] - results['scalar']))))
        if difference > 1e-12:
            raise RuntimeError('Monthly regression paths disagree beyond tolerance.')
    medians = {name: statistics.median(times) for name, times in timings.items()}
    return {'kind': 'calendar_regression_performance', 'data_kind': 'synthetic',
            'implementation_sha256': implementation_digest(), 'raw_data_retained': False,
            'case': {'months': months, 'observations_per_month': days, 'assets': assets, 'seed': 281, 'repeats': repeats,
                     'missingness': 'First two observations missing for every tenth asset; two shared observation patterns.'},
            'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__},
            'timings': timings, 'median_seconds': medians, 'speedup': medians['scalar'] / medians['batched'],
            'maximum_numeric_difference': difference,
            'limitations': ['Measures monthly FF3 residual-volatility computation only, not downloads, all signal transformations or end-to-end research.',
                            'Shared observation masks allow shared design solves. Per-asset distinct missingness reduces this benefit.',
                            'Synthetic timing and parity experiment, not alpha evidence; no raw files generated.']}


def benchmark_engine(days=756, assets=40, repeats=3, profile=False):
    if not 1 <= repeats <= 5 or days * assets > 150_000:
        raise ValueError("Use 1..5 repeats and at most 150,000 cells for the bounded benchmark.")
    panel = synthetic_panel(days, assets, seed=7)
    timings = {"read_csv_seconds": [], "factor_seconds": [], "evaluation_seconds": []}
    with tempfile.TemporaryDirectory(prefix="digalpha-benchmark-") as directory:
        path = Path(directory) / "temporary.csv"
        panel_to_long(panel).to_csv(path, index=False)
        byte_count = path.stat().st_size
        for repeat in range(repeats):
            before = time.perf_counter()
            loaded = read_panel_csv(path, panel.provenance)
            timings["read_csv_seconds"].append(time.perf_counter() - before)
            before = time.perf_counter()
            factors = compute_factors(loaded)
            timings["factor_seconds"].append(time.perf_counter() - before)
            before = time.perf_counter()
            results = evaluate(loaded, factors, BacktestConfig())
            timings["evaluation_seconds"].append(time.perf_counter() - before)
            print(json.dumps({"repeat": repeat + 1, **{k: round(v[-1], 4) for k, v in timings.items()}}), flush=True)
    profile_text = None
    if profile:
        profiler = cProfile.Profile()
        profiler.runcall(compute_factors, panel)
        output = io.StringIO()
        pstats.Stats(profiler, stream=output).sort_stats("cumulative").print_stats(12)
        profile_text = output.getvalue()
    return {
        "kind": "engineering_performance_benchmark", "implementation_sha256": implementation_digest(),
        "case": {"days": days, "assets": assets, "seed": 7, "repeats": repeats},
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
        "temporary_csv_bytes": byte_count, "raw_data_retained": False,
        "timings": timings, "median_seconds": {key: statistics.median(value) for key, value in timings.items()},
        "holdout_metrics": {name: value["holdout"]["metrics"] for name, value in results["factors"].items()},
        "profile": profile_text,
        "limitations": ["Repeated warm filesystem-cache runs, not cold-disk throughput.",
                        "Same machine, dimensions and repeat count are required for comparison.",
                        "Synthetic input: performance measurements are not alpha evidence."],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=756)
    parser.add_argument("--assets", type=int, default=40)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    record = benchmark_engine(args.days, args.assets, args.repeats, args.profile)
    print(json.dumps({"medians": record["median_seconds"], **save_report(BoundedStore(Path(".digalpha")), record)}, indent=2))
