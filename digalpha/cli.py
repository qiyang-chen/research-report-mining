"""Explicit commands: imports, catalog and demo never call the network."""

import argparse
import hashlib
import json
import platform
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .backtest import BacktestConfig, evaluate
from .benchmarks import fetch_benchmark
from .beta import beta_study_specs
from .beta_study import BetaStudyConfig, fetch_beta_inputs, fetch_industry_research_inputs, monthly_schedule, run_beta_study
from .calendar_signals import calendar_specs
from .calendar_study import CalendarStudyConfig, calendar_protocol, run_calendar_study
from .calibration import calibrate_inference
from .sharpe_calibration import calibration_protocol, run_sharpe_calibration
from .inference_comparison import comparison_protocol, run_inference_comparison
from .studentized_benchmark import benchmark_studentized
from .book_grid_benchmark import benchmark_book_grid
from .study_inference import prepare_study_inference, run_study_inference
from .seasonality_data import fetch_seasonality_inputs
from .seasonality_study import pack_inputs, seasonality_protocol, seasonality_specs, run_seasonality_study
from .seasonality_benchmark import benchmark_seasonality
from .report_refs import read_report_reference
from .controls import compare_portfolio_controls
from .data import panel_fingerprint, prefix_panel, read_panel_csv, synthetic_panel
from .diagnostics import signal_diagnostics
from .discovery import generate_candidates, run_discovery
from .experiments import record_attempt_failure, register_plan, register_study_plan
from .factor_data import fetch_factor_inputs, fetch_monthly_factors, month_key
from .factor_mixture import mixture_input_trace, mixture_protocol, mixture_specs, run_factor_mixture
from .mixture_reference import benchmark_mixture_allocation
from .ensemble import add_learned_blend
from .factors import catalog, compute_factors
from .industry import fetch_industry_panel, industry_candidates
from .library import build_library
from .library_cache import build_library_cached, save_current_library
from .size_momentum_data import fetch_size_momentum_inputs
from .size_momentum import pack_size_inputs, run_size_momentum, size_protocol, size_specs
from .study_inputs import load_size_input_report
from .size_hedge import hedge_protocol, hedge_specs, run_size_hedge
from .hedge_attribution import audit_hedge_attribution
from .hedge_controls import control_specs, control_protocol, run_hedge_controls
from .bootstrap_benchmark import benchmark_bootstrap
from .library_benchmark import benchmark_library
from .performance import benchmark_beta_ledger, benchmark_calendar_regression, benchmark_engine, implementation_digest
from .path_signals import path_specs
from .path_study import PathStudyConfig, path_protocol, run_path_study
from .quality import audit_panel
from .report import save_report
from .replay import replay_report
from .research import draft_research
from .storage import BoundedStore
from .integrity import read_bounded_json
from .doctor import inspect_store
from .sources import scan_research
from .source_benchmark import benchmark_source_reader, verify_official_source_readers
from .path_benchmark import benchmark_path_calculation, compare_path_measures
from .return_precision import benchmark_return_access, inspect_return_precision
from .volatility import VolatilityConfig, overlay_specs, run_volatility_study
from .crash_data import fetch_momentum_inputs
from .crash_study import CrashConfig, crash_protocol, crash_specs, run_crash_study
from .crash_benchmark import benchmark_crash_regression
from .momentum_audit import audit_author_momentum
from .momentum_monthly import fetch_monthly_momentum_inputs
from .momentum_extension import extension_config, extension_protocol, extension_specs, pack_extension_inputs, run_momentum_extension
from dataclasses import asdict


def load_csv_input(args):
    if not args.provenance:
        raise ValueError("--provenance is required for an existing CSV.")
    selected = [s.strip() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
    panel = read_panel_csv(args.csv, args.provenance, start=args.start, end=args.end, symbols=selected)
    identity = {"provider": "existing_csv", "panel_fingerprint": panel_fingerprint(panel),
                "source_scope": hashlib.sha256(str(args.csv.resolve()).encode()).hexdigest(),
                "source_bytes": args.csv.stat().st_size,
                "slice": {"start": args.start, "end": args.end, "symbols": selected}}
    return panel, identity


def integer_grid(text):
    try:
        return tuple(int(value.strip()) for value in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected a comma-separated integer grid.") from exc


def parser():
    root = argparse.ArgumentParser(description="digAlpha: U.S. research → factor → diagnosis → variant")
    root.add_argument("--store", type=Path, default=Path(".digalpha"), help="Metadata/report directory, 32 MiB hard budget")
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("catalog", help="List implemented signals and retained research backlog")
    commands.add_parser('doctor', help='Read-only structural integrity and storage-budget check')
    workflow = commands.add_parser('workflow', help='Run a strict configuration with durable step receipts')
    workflow.add_argument('config', type=Path)
    workflow.add_argument('--resume', help='Resume a prior job after verifying its configuration, implementation and artifacts')
    workflow.add_argument('--validate-only', action='store_true', help='Validate configuration without creating the store or running tasks')
    status = commands.add_parser('workflow-status', help='Inspect a job without executing or retrying it')
    status.add_argument('job_id')
    commands.add_parser('workflow-list',help='List bounded local jobs without running them')
    cancel=commands.add_parser('workflow-cancel',help='Request cooperative cancellation at a safe boundary')
    cancel.add_argument('job_id')
    cancel.add_argument('--reason',default='Operator requested cancellation')
    commands.add_parser('operations',help='Show the explicit registered workflow capabilities')
    export=commands.add_parser('snapshot-export',help='Create a bounded verified research snapshot; never delete source files')
    export.add_argument('destination',type=Path)
    snapshot_check=commands.add_parser('snapshot-check',help='Verify snapshot members and hashes without restoring')
    snapshot_check.add_argument('archive',type=Path)
    restore=commands.add_parser('snapshot-restore',help='Restore into a new directory after staged verification')
    restore.add_argument('archive',type=Path)
    restore.add_argument('destination',type=Path)
    seasonal = commands.add_parser('seasonality-study', help='Fixed U.S. monthly industry seasonality controls; bounded downloads')
    seasonal.add_argument('--bootstrap-repeats', type=int, default=1999)
    commands.add_parser('seasonality-performance', help='Compare complete direct-lag and shared seasonality target calculations')
    library = commands.add_parser("library", help="Offline factor/source/experiment evidence index; never ranks or promotes factors")
    library_output = library.add_mutually_exclusive_group()
    library_output.add_argument("--report", action="store_true", help="Save an immutable searchable HTML/JSON index snapshot")
    library_output.add_argument('--view', action='store_true', help='Update the reusable library.html view without another immutable index snapshot')
    library.add_argument('--no-cache', action='store_true', help='Fully parse source reports; bypass the bounded content-verified metadata cache')
    library_perf = commands.add_parser('library-performance', help='Compare full source parsing with content-verified index projections; preserve all experiments')
    library_perf.add_argument('--repeats', type=int, default=3)
    scan = commands.add_parser("research-scan", help="Explicit small U.S. research registry scan; no market downloads or code execution")
    scan.add_argument("--category", default="Price")
    scan.add_argument("--limit", type=int, default=12)
    scan.add_argument("--signals", help="Comma-separated upstream identifiers; overrides category/limit selection")
    commands.add_parser('research-feeds',help='List official U.S. RSS sources; no network request')
    poll=commands.add_parser('research-poll',help='Check selected official RSS sources once; retain only changed metadata, no PDF/LLM')
    poll.add_argument('--feeds',default='nber_ap,nber_cf,fed_feds',help='Comma-separated fixed source IDs')
    inbox=commands.add_parser('research-inbox',help='Read retained paper metadata and literal keyword review hints offline')
    inbox.add_argument('--limit',type=int,default=40)
    inbox.add_argument('--priority-only',action='store_true')
    inbox.add_argument('--report',action='store_true',help='Explicitly save a bounded JSON/HTML inbox view')
    status=commands.add_parser('research-status',help='Check RSS collection quota and success freshness offline')
    status.add_argument('--feeds',default='nber_ap,nber_cf,fed_feds')
    status.add_argument('--max-age-minutes',type=int,default=75)
    review=commands.add_parser('research-review-template',help='Create a manual source review draft offline; stdout only')
    review.add_argument('--source-type',choices=['feed','catalog'],required=True)
    review.add_argument('--source',required=True)
    review.add_argument('--operation',help='Optional registered offline research operation; never inferred from prose')
    review.add_argument('--input-file',help='Existing neighboring report for an offline operation')
    submit=commands.add_parser('research-review-submit',help='Append an immutable bounded review; never runs an experiment')
    submit.add_argument('draft',type=Path)
    commands.add_parser('research-reviews',help='List latest reviews, missing data and executable-plan readiness offline')
    plan=commands.add_parser('research-review-plan',help='Validate a frozen review and emit its offline workflow TOML')
    plan.add_argument('review_file')
    for name,help_text in [('china-data-audit','Read existing Chinese ZIP/CSV coverage; no extraction or network'),
                           ('china-price-audit','Check price normalization and reported return consistency before research'),
                           ('china-basis-audit','Diagnose return conventions and reference overlap; never repair prices or approve research'),
                           ('china-quote-audit','Check local VWAP return timing, observed coverage and adjustment/quote units offline'),
                           ('china-vwap-study','Run a separate native VWAP rank adaptation with scale-invariant daily amplitudes'),
                           ('china-vwap-replay','Reexecute the native VWAP adaptation against its bound inputs'),
                           ('china-complete-study','Evaluate complete local VWAP chains with coverage and fixed past-only signals'),
                           ('china-complete-replay','Reexecute complete-case evaluation against its bound inputs'),
                           ('china-amplitude-study','Run fixed Chinese amplitude-factor comparisons on existing local data'),
                           ('china-amplitude-replay','Recompute a Chinese amplitude report against its original external inputs'),
                           ('china-gap-audit','Diagnose endpoint gaps and cross-source quote presence offline; stdout only'),
                           ('china-execution-study','Fixed long-only holdings/cash scenarios and gap evidence on existing Chinese inputs'),
                           ('china-execution-replay','Reexecute Chinese holdings scenarios with bound code and input hashes')]:
        china=commands.add_parser(name,help=help_text)
        china.add_argument('--qlib-zip',type=Path,required=True)
        china.add_argument('--context-root',type=Path,required=True)
        if name.endswith('-replay'): china.add_argument('report',type=Path)
        else: china.add_argument('--universe',choices=['csi300','csi500'],default='csi500')
        if name.endswith('-study'): china.add_argument('--bootstrap-repeats',type=int,default=999)
        if name in {'china-price-audit','china-basis-audit','china-quote-audit'}:
            china.add_argument('--report',action='store_true',help='Save a small immutable diagnostic report')
        if name=='china-basis-audit': china.add_argument('--reference-zip',type=Path,required=True)
    for name in ('china-attribution', 'china-attribution-replay'):
        attribution=commands.add_parser(name,help='Explain an existing complete-case study using fixed cross-sectional controls')
        attribution.add_argument('report',type=Path)
        attribution.add_argument('--qlib-zip',type=Path,required=True)
        attribution.add_argument('--context-root',type=Path,required=True)
    for name in ('china-stability','china-stability-replay'):
        stability=commands.add_parser(name,help='Check factor-improvement stability using only bound monthly reports')
        stability.add_argument('report',type=Path)
    demo = commands.add_parser("demo", help="Offline in-memory synthetic engineering check")
    demo.add_argument("--days", type=int, default=1008)
    demo.add_argument("--assets", type=int, default=40)
    demo.add_argument("--seed", type=int, default=7)
    real = commands.add_parser("run", help="Evaluate an existing bounded, point-in-time daily CSV")
    real.add_argument("csv", type=Path)
    real.add_argument("--provenance", required=True, help="Provider, vintage, universe policy and adjustment conventions")
    for sub in (demo, real):
        sub.add_argument("--cost-bps", type=float, default=10)
        sub.add_argument("--borrow-bps", type=float, default=100)
        sub.add_argument("--horizon", type=int, default=21)
    discovery = commands.add_parser("discover", help="Offline fixed candidate search with purged validation and held-out evaluation")
    discovery.add_argument("--csv", type=Path)
    discovery.add_argument("--provenance")
    discovery.add_argument("--days", type=int, default=2520)
    discovery.add_argument("--assets", type=int, default=40)
    discovery.add_argument("--seed", type=int, default=7)
    for sub in (real, discovery):
        sub.add_argument("--start", help="Inclusive CSV slice start; include indicator warmup history")
        sub.add_argument("--end", help="Inclusive CSV slice end")
        sub.add_argument("--symbols", help="Comma-separated security IDs; avoids retaining unrelated rows")
    industry = commands.add_parser("industry-study", help="Explicit in-memory U.S. industry-portfolio research experiment; no LLM")
    industry.add_argument("--start", default="1990-01-01")
    industry.add_argument("--end")
    industry.add_argument("--holdout-start", default="2018-01-01")
    for sub in (discovery, industry):
        sub.add_argument("--cost-bps", type=float, default=10)
        sub.add_argument("--bootstrap-repeats", type=int, default=499)
        sub.add_argument("--learned-blend", action="store_true", help="Add three causal rolling ridge candidates; no LLM")
    for sub in (demo, real, discovery, industry):
        sub.add_argument("--portfolio-method", choices=["quantile", "buffered_quantile", "neutral_rank"], default="quantile")
        sub.add_argument("--max-asset-weight", type=float, help="Uniformly scale gross exposure to respect this absolute position cap")
    performance = commands.add_parser("performance", help="Repeatable in-memory computation and temporary-CSV I/O benchmark")
    performance.add_argument("--days", type=int, default=756)
    performance.add_argument("--assets", type=int, default=40)
    performance.add_argument("--repeats", type=int, default=3)
    ledger_performance = commands.add_parser("ledger-performance", help="Offline batched-vs-separate daily-accounting benchmark with numerical parity checks")
    ledger_performance.add_argument("--repeats", type=int, default=3)
    calendar_performance = commands.add_parser("calendar-performance", help="Offline batched-vs-scalar monthly FF3 regression benchmark")
    calendar_performance.add_argument("--assets", type=int, default=100)
    calendar_performance.add_argument("--repeats", type=int, default=3)
    source_performance = commands.add_parser('source-performance', help='Offline ZIP reader timing, peak allocation and value-parity benchmark')
    source_performance.add_argument('--repeats', type=int, default=3)
    path_performance = commands.add_parser('path-performance', help='Offline path-calculation timing, allocations and canonical-tie comparison')
    path_performance.add_argument('--days', type=int, default=5000)
    path_performance.add_argument('--assets', type=int, default=100)
    path_performance.add_argument('--repeats', type=int, default=3)
    return_performance = commands.add_parser('return-performance', help='Offline source-return access benchmark, including price-binding checks and copy overhead')
    return_performance.add_argument('--days', type=int, default=5000)
    return_performance.add_argument('--assets', type=int, default=100)
    return_performance.add_argument('--repeats', type=int, default=3)
    return_precision = commands.add_parser('return-precision', help='Explicit bounded industry download; inspect source/price-roundtrip precision without storing inputs')
    return_precision.add_argument('--industries', type=int, choices=(12, 49), default=49)
    return_precision.add_argument('--start', default='1990-01-01')
    return_precision.add_argument('--end')
    commands.add_parser('source-verify', help='Explicit bounded download of seven official sources; compare new and archived parsers without storing data')
    sharpe_calibration = commands.add_parser('calibrate-sharpe', help='Offline known-truth Sharpe interval coverage, false positives and power; full fixed simulation grid')
    sharpe_calibration.add_argument('--trials', type=int, default=200)
    sharpe_calibration.add_argument('--bootstrap-repeats', type=int, default=999)
    sharpe_calibration.add_argument('--seed', type=int, default=37119)
    inference_comparison = commands.add_parser('compare-inference', help='Predeclared old versus HAC-studentized Sharpe interval calibration; synthetic, no market download')
    inference_comparison.add_argument('--trials', type=int, default=200)
    inference_comparison.add_argument('--bootstrap-repeats', type=int, default=999)
    inference_comparison.add_argument('--seed', type=int, default=48271)
    studentized_perf = commands.add_parser('studentized-performance', help='Scalar versus batched Bartlett HAC bootstrap-t; full numerical comparison')
    studentized_perf.add_argument('--bootstrap-repeats', type=int, default=999)
    studentized_perf.add_argument('--trials', type=int, default=3)
    book_grid_perf = commands.add_parser('inference-grid-performance', help='Whole five-method timing with shared book scores and identical resample reuse')
    book_grid_perf.add_argument('--bootstrap-repeats', type=int, default=999)
    book_grid_perf.add_argument('--trials', type=int, default=3)
    study_inference = commands.add_parser('study-inference', help='Offline post-result method sensitivity for a verified hedge-control study; no new factor evidence')
    study_inference.add_argument('report', type=Path)
    study_inference.add_argument('--calibration', type=Path, required=True, help='Saved v0.20 method-comparison context in the same store; outcomes are not recalibrated')
    calibration = commands.add_parser("calibrate", help="Offline null/signal controls for multiple-trial inference; no market claims")
    calibration.add_argument("--trials", type=int, default=60)
    calibration.add_argument("--bootstrap-repeats", type=int, default=199)
    commands.add_parser("controls-check", help="Offline fixed ablation of turnover buffers and exact portfolio exposure controls")
    volatility = commands.add_parser("volatility-study", help="Explicit small U.S. factor download; fixed monthly risk-overlay experiment, no LLM")
    volatility.add_argument("--start-month", default="1964-01")
    volatility.add_argument("--end-month")
    volatility.add_argument("--holdout-month", default="2018-01")
    volatility.add_argument("--overlay-cost-bps", type=float, default=10)
    volatility.add_argument("--financing-spread-bps", type=float, default=50)
    volatility.add_argument("--bootstrap-repeats", type=int, default=999)
    crash = commands.add_parser('crash-study', help='Author US momentum deciles in RAM; fixed historical crash-overlay experiment, no LLM')
    crash.add_argument('--calibration-start', default='1950-01')
    crash.add_argument('--evaluation-start', default='1990-01')
    crash.add_argument('--bootstrap-repeats', type=int, default=999)
    crash.add_argument('--ca-bundle', help='Optional PEM CA trust bundle for the author host; TLS verification stays enabled')
    crash_perf = commands.add_parser('crash-performance', help='Offline expanding-regression versus full-refit benchmark')
    crash_perf.add_argument('--months', type=int, default=1080)
    crash_perf.add_argument('--repeats', type=int, default=3)
    author_audit = commands.add_parser('momentum-audit', help='Author daily/monthly leg disagreement and conservative precision bounds; raw data remain in RAM')
    author_audit.add_argument('--ca-bundle')
    extension = commands.add_parser('momentum-extension', help='Fixed 6/12-month risk adaptation on updated monthly US deciles; post-2016 historical evaluation')
    extension.add_argument('--bootstrap-repeats', type=int, default=999)
    mixture = commands.add_parser('factor-mixture', help='Fixed US value/momentum/profitability blends and exposure diagnostics; monthly inputs only')
    mixture.add_argument('--bootstrap-repeats', type=int, default=999)
    size_mom = commands.add_parser('size-momentum', help='Fixed US size-conditioned momentum, weighting and return-attribution diagnostics; three small monthly sources')
    size_mom.add_argument('--bootstrap-repeats', type=int, default=999)
    hedge = commands.add_parser('size-hedge', help='Offline causal market-hedge experiment using a neighboring size-momentum report; no duplicate input matrix')
    hedge.add_argument('source_report', type=Path, help='Original size-momentum JSON in the selected --store')
    hedge.add_argument('--bootstrap-repeats', type=int, default=999)
    hedge_audit = commands.add_parser('hedge-attribution', help='Post-result market-exposure/timing decomposition; mean-weight controls are hindsight diagnostics, never tradable candidates')
    hedge_audit.add_argument('source_report', type=Path)
    controls = commands.add_parser('hedge-controls', help='Causal launch/development static controls; five bootstrap blocks and two seeds, offline referenced inputs')
    controls.add_argument('source_report', type=Path, help='Original size-momentum JSON in the selected --store')
    controls.add_argument('--bootstrap-repeats', type=int, default=4999)
    bootstrap_perf = commands.add_parser('bootstrap-performance', help='Bounded batch bootstrap versus frozen v0.17 scalar implementation')
    bootstrap_perf.add_argument('--months', type=int, default=117)
    bootstrap_perf.add_argument('--contrasts', type=int, default=15)
    bootstrap_perf.add_argument('--bootstrap-repeats', type=int, default=4999)
    bootstrap_perf.add_argument('--trials', type=int, default=3)
    mixture_perf = commands.add_parser('mixture-performance', help='Offline batched covariance/allocation versus scalar reference benchmark')
    mixture_perf.add_argument('--months', type=int, default=753)
    mixture_perf.add_argument('--repeats', type=int, default=3)
    for command, description in (("beta-study", "Small U.S. industry/market download; fixed beta-estimator ablations"),
                                  ("calendar-study", "Small U.S. industry/FF3 download; fixed MAX, idiosyncratic volatility, controls and blend"),
                                  ("path-study", "U.S. FIP-inspired conditional momentum; fixed industry books and daily cost scenarios")):
        study = commands.add_parser(command, help=description)
        study.add_argument("--start", default="1990-01-01")
        study.add_argument("--end")
        study.add_argument("--holdout-start", default="2018-01-01")
        study.add_argument("--cost-bps", type=float, default=10)
        study.add_argument("--borrow-bps", type=float, default=100)
        study.add_argument("--financing-spread-bps", type=float, default=50)
        study.add_argument("--bootstrap-repeats", type=int, default=999)
        study.add_argument('--return-basis', choices=('source', 'price'), default='source',
                           help='Preserve parsed daily source returns (default), or explicitly reproduce legacy price-derived returns')
        if command in {'calendar-study', 'path-study'}:
            study.add_argument('--industries', type=int, choices=(12, 49), default=49 if command == 'path-study' else 12,
                               help='Official industry universe; related histories are never treated as independent evidence')
        if command == 'path-study':
            study.add_argument('--verify-previous-arithmetic', action='store_true',
                               help='Compare frozen scalar and current path scores/targets on the same in-memory inputs; no additional download')
    replay = commands.add_parser("verify-study", help="Offline derived-trace replay of volatility, beta, calendar or path studies; no market download")
    replay.add_argument("report", type=Path)
    replay.add_argument("--bootstrap-repeats", type=int, default=499)
    for command, description in (("audit", "Descriptive data-quality checks; no repairs or inferred historical fundamentals"),
                                  ("diagnose", "Development-only IC decay, delay, persistence and factor-redundancy diagnostics")):
        sub = commands.add_parser(command, help=description)
        source = sub.add_mutually_exclusive_group()
        source.add_argument("--csv", type=Path)
        source.add_argument("--industry", action="store_true", help="Explicitly fetch the small official U.S. industry portfolio source")
        sub.add_argument("--provenance")
        sub.add_argument("--start")
        sub.add_argument("--end")
        sub.add_argument("--symbols")
        sub.add_argument("--days", type=int, default=2520)
        sub.add_argument("--assets", type=int, default=40)
        sub.add_argument("--seed", type=int, default=7)
        if command == "diagnose":
            sub.add_argument("--holdout-start", help="Default: 2018-01-01 for industry data, chronological 70/30 for stock data")
            sub.add_argument("--horizons", type=integer_grid, default=(1, 5, 21, 63))
            sub.add_argument("--delays", type=integer_grid, default=(1, 5, 21))
            sub.add_argument("--factors", help="Comma-separated factor IDs; defaults to all fixed signals for the source")
            sub.add_argument("--bootstrap-repeats", type=int, default=199)
    commands.add_parser("benchmark", help="Explicitly download one small official U.S. factor file into memory")
    commands.add_parser("storage", help="Display current metadata usage; raw-data cache is always disabled")
    commands.add_parser("runs", help="List the last 10 saved summaries")
    research = commands.add_parser("research", help="Create a manual template or optional LLM research draft")
    research.add_argument("--source", required=True, help="Source ID from catalog")
    research.add_argument("--text", required=True, type=Path, help="Existing UTF-8 excerpt, <=24 KB; never copied to the store")
    research.add_argument("--enable-llm", action="store_true", help="Also requires explicit environment enablement and key")
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    plan_record, store = None, None
    try:
        cards = catalog()
        if args.command == "catalog":
            print(json.dumps(cards, ensure_ascii=False, indent=2))
            return 0
        if args.command=='research-feeds':
            from .research_feeds import FEEDS
            print(json.dumps({'feeds':FEEDS,'automatic_scheduling_enabled':None,'scheduling_owner':'External Windows Task Scheduler'},ensure_ascii=False,indent=2)); return 0
        if args.command in {'china-stability','china-stability-replay'}:
            from .china_stability import command
            from .network import network_policy
            with network_policy(False):
                result=command(args.report,args.store,replay=args.command.endswith('-replay'))
            print(json.dumps(result,ensure_ascii=False,indent=2)); return 0
        if args.command in {'china-attribution','china-attribution-replay'}:
            from .china_attribution import command
            from .network import network_policy
            with network_policy(False):
                result=command(args.report,args.qlib_zip,args.context_root,args.store,replay=args.command.endswith('-replay'))
            print(json.dumps(result,ensure_ascii=False,indent=2)); return 0
        if args.command in {'china-data-audit','china-price-audit','china-basis-audit','china-quote-audit','china-vwap-study','china-vwap-replay','china-complete-study','china-complete-replay','china-amplitude-study','china-amplitude-replay','china-gap-audit','china-execution-study','china-execution-replay'}:
            from .china_data import inspect_china_sources,load_china_inputs
            from .china_amplitude import protocol,definitions,run_china_amplitude
            from .network import network_policy
            execution_mode=args.command in {'china-gap-audit','china-execution-study','china-execution-replay'}
            make_protocol=protocol; run_operation=run_china_amplitude; expected_kind='china_amplitude_study'
            native_mode=args.command in {'china-vwap-study','china-vwap-replay','china-complete-study','china-complete-replay'}
            if native_mode:
                from .china_vwap import protocol as native_protocol,definitions,load_native_inputs,run_native_study
                make_protocol=native_protocol; run_operation=run_native_study; expected_kind='china_vwap_study'
            if args.command in {'china-complete-study','china-complete-replay'}:
                from .china_complete_case import protocol as complete_protocol,definitions,run_complete_study
                make_protocol=complete_protocol; run_operation=run_complete_study; expected_kind='china_complete_case_study'
            if execution_mode:
                from .china_execution import protocol as execution_protocol,run_china_execution
                make_protocol=execution_protocol; run_operation=run_china_execution; expected_kind='china_execution_study'
            with network_policy(False):
                if args.command=='china-data-audit':
                    record=inspect_china_sources(args.qlib_zip,args.context_root,args.universe)
                    print(json.dumps(record,ensure_ascii=False,indent=2)); return 0
                if args.command=='china-price-audit':
                    from .china_price_integrity import audit_china_prices
                    code=implementation_digest()
                    record=audit_china_prices(args.qlib_zip,args.context_root,args.universe)
                    if implementation_digest()!=code: raise ValueError('Implementation changed during price audit.')
                    record.update(engine_version=__version__,implementation_sha256=code)
                    result=dict(record)
                    if args.report: result['saved']=save_report(BoundedStore(args.store),record)
                    print(json.dumps(result,ensure_ascii=False,indent=2))
                    return 2 if record['status']=='blocked' else 0
                if args.command=='china-basis-audit':
                    from .china_basis import audit_return_basis
                    code=implementation_digest()
                    record=audit_return_basis(args.qlib_zip,args.context_root,args.reference_zip,args.universe)
                    if implementation_digest()!=code: raise ValueError('Implementation changed during basis diagnosis.')
                    record.update(engine_version=__version__,implementation_sha256=code)
                    result=dict(record)
                    if args.report: result['saved']=save_report(BoundedStore(args.store),record)
                    print(json.dumps(result,ensure_ascii=False,indent=2)); return 0
                if args.command=='china-quote-audit':
                    from .china_quote_contract import audit_quote_contract
                    code=implementation_digest()
                    record=audit_quote_contract(args.qlib_zip,args.context_root,args.universe)
                    if implementation_digest()!=code: raise ValueError('Implementation changed during quote diagnosis.')
                    record.update(engine_version=__version__,implementation_sha256=code,
                                  runtime={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__})
                    result=dict(record)
                    if args.report: result['saved']=save_report(BoundedStore(args.store),record)
                    print(json.dumps(result,ensure_ascii=False,indent=2)); return 0
                old=None
                runtime={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__}
                if args.command.endswith('-replay'):
                    old,_=read_bounded_json(args.report)
                    if old.get('kind')!=expected_kind: raise ValueError('Expected the matching Chinese study report kind.')
                    if (old.get('universe') not in {'csi300','csi500'} or not isinstance(old.get('protocol'),dict)
                            or not isinstance(old.get('data_identity'),dict)):
                        raise ValueError('Incomplete Chinese study replay metadata.')
                    universe=old['universe']; repeats=old['protocol'].get('bootstrap_repeats')
                    if old['protocol']!=make_protocol(repeats) or old.get('implementation_sha256')!=implementation_digest():
                        raise ValueError('Chinese study code or protocol changed; retain old evidence and create an explicit new experiment.')
                    if old.get('runtime')!=runtime: raise ValueError('Chinese study runtime versions changed; exact replay requires the recorded runtime.')
                else: universe=args.universe; repeats=getattr(args,'bootstrap_repeats',999)
                fixed=make_protocol(repeats); code=implementation_digest()
                try:
                    inputs=(load_native_inputs(args.qlib_zip,args.context_root,universe) if native_mode else
                            load_china_inputs(args.qlib_zip,args.context_root,universe,include_execution=execution_mode,
                                              diagnostic_only=args.command=='china-gap-audit'))
                except zipfile.BadZipFile as exc: raise ValueError('Invalid Chinese source ZIP archive.') from exc
                if implementation_digest()!=code: raise ValueError('Implementation changed during Chinese data loading; restart the command.')
                if args.command=='china-gap-audit':
                    from .china_gaps import gap_audit
                    record=gap_audit(inputs); record.update(data_identity=inputs.identity,data_audit=inputs.audit,raw_data_copied_bytes=0,llm_calls=0)
                    print(json.dumps(record,ensure_ascii=False,indent=2)); return 0
                if old is not None and inputs.identity!=old['data_identity']: raise ValueError('External Chinese input hashes changed.')
                if old is None:
                    store=BoundedStore(args.store)
                    plan_record=register_study_plan(store,fixed,definitions(),inputs.identity,inputs.dates[0]['signal'],inputs.dates[-1]['exit'])
                record=run_operation(inputs,repeats)
                if implementation_digest()!=code: raise ValueError('Implementation changed during Chinese research; results not published.')
                if old is not None:
                    if any(old.get(key)!=value for key,value in record.items()): raise ValueError('Chinese study numerical replay differs from the saved report.')
                    print(json.dumps({'status':'matched','kind':expected_kind.replace('_study','_replay'),'signal_sha256':record['signal_sha256'],
                                      'months':len(inputs.dates),'raw_data_copied_bytes':0,'network_calls':0,
                                      'scope':'Same-engine full reexecution with source hashes; independent formula tests are separate.'},indent=2)); return 0
                record.update(universe=universe,experiment_plan=plan_record,engine_version=__version__,implementation_sha256=code,runtime=runtime)
                paths=save_report(store,record)
                print(json.dumps({'saved':paths,'summary':record['summary']['post_publication'],'audit':record['data_audit'],
                                  'inference':record['inference']['post_publication']},ensure_ascii=False,indent=2)); return 0
        if args.command=='research-status':
            from .research_polling import polling_status
            record=polling_status(args.store,selected=args.feeds.split(','),max_age_minutes=args.max_age_minutes)
            print(json.dumps(record,ensure_ascii=False,indent=2))
            return 3 if record['status']=='blocked_capacity' else 2 if record['status'] in {'needs_attention','stale','incomplete'} else 0
        if args.command in {'research-review-template','research-review-submit','research-reviews','research-review-plan'}:
            from .research_reviews import review_template,submit_review,review_index,check_review_plan,workflow_toml,LIMIT
            from types import SimpleNamespace
            from .storage_audit import _reject_link
            _reject_link(args.store)
            if not args.store.is_dir(): raise ValueError('Review commands require an existing ordinary research directory.')
            reader=SimpleNamespace(root=args.store.resolve())
            if args.command=='research-review-template':
                record=review_template(reader,args.source_type,args.source,operation=args.operation,input_file=args.input_file)
            elif args.command=='research-review-submit':
                draft,_=read_bounded_json(args.draft,maximum=LIMIT)
                record=submit_review(BoundedStore(args.store),draft)
            elif args.command=='research-review-plan':
                print(workflow_toml(check_review_plan(reader,args.review_file)),end=''); return 0
            else: record=review_index(reader)
            print(json.dumps(record,ensure_ascii=False,indent=2)); return 0
        if args.command in {'research-poll','research-inbox'}:
            from .research_feeds import FEEDS
            from .research_inbox import poll_feed,research_inbox
            if args.command=='research-poll':
                from .research_polling import poll_sources
                record=poll_sources(BoundedStore(args.store),args.feeds.split(','))
                print(json.dumps(record,ensure_ascii=False,indent=2)); return record['exit_code']
            if args.store.is_symlink() or not args.store.is_dir(): raise ValueError('Inbox requires an existing ordinary research directory.')
            from types import SimpleNamespace
            record=research_inbox(SimpleNamespace(root=args.store.resolve()),args.limit,args.priority_only)
            if args.report: record.update(saved_view=save_report(BoundedStore(args.store),record))
            print(json.dumps(record,ensure_ascii=False,indent=2)); return 2 if record['status']=='needs_attention' else 0
        if args.command == 'workflow':
            from .workflows import run_workflow, validate_workflow
            config = validate_workflow(args.config)
            if args.validate_only:
                if args.resume:
                    raise ValueError('--validate-only and --resume are mutually exclusive.')
                print(json.dumps({'valid': True, 'configuration': config}, ensure_ascii=False, indent=2))
                return 0
            store = BoundedStore(args.store)
            print(json.dumps(run_workflow(store, args.config, resume=args.resume), ensure_ascii=False, indent=2))
            return 0
        if args.command == 'doctor':
            record = inspect_store(args.store)
            print(json.dumps(record, ensure_ascii=False, indent=2))
            return 0 if record['status'] == 'healthy' else 2
        if args.command == 'storage':
            from .storage_audit import inspect_storage
            record = inspect_storage(args.store)
            print(json.dumps(record, ensure_ascii=False, indent=2))
            return 2 if record['status'] == 'over_budget' else 0
        if args.command in {'snapshot-export','snapshot-check','snapshot-restore'}:
            from .snapshots import export_snapshot,inspect_snapshot,restore_snapshot
            if args.command=='snapshot-export':
                if not args.store.is_dir(): raise ValueError('Snapshot export requires an existing store.')
                result=export_snapshot(BoundedStore(args.store),args.destination)
            elif args.command=='snapshot-check':
                result=inspect_snapshot(args.archive)
            else:
                result=restore_snapshot(args.archive,args.destination)
            print(json.dumps(result,ensure_ascii=False,indent=2)); return 0
        if args.command == 'operations':
            from .operation_registry import operation_registry
            print(json.dumps(operation_registry(),ensure_ascii=False,indent=2))
            return 0
        if args.command in {'workflow-list','workflow-cancel'}:
            from .workflow_control import list_workflows,request_cancellation
            if not args.store.is_dir():
                raise ValueError('Workflow control requires an existing store.')
            store=BoundedStore(args.store)
            result=list_workflows(store) if args.command=='workflow-list' else request_cancellation(store,args.job_id,args.reason)
            print(json.dumps(result,ensure_ascii=False,indent=2))
            return 0
        if args.command == 'workflow-status':
            from .workflows import workflow_status
            if not args.store.is_dir():
                raise ValueError('Workflow status requires an existing store.')
            print(json.dumps(workflow_status(BoundedStore(args.store), args.job_id), ensure_ascii=False, indent=2))
            return 0
        store = BoundedStore(args.store)
        if args.command == "runs":
            for path in sorted(store.root.glob("run-*.json"), reverse=True)[:10]:
                record, _ = read_bounded_json(path)
                print(f'{record["run_id"]}  {record["kind"]}')
            return 0
        if args.command == "library":
            record = build_library(store, cards) if args.no_cache else build_library_cached(store, cards)
            summary = {"entry_count": record["entry_count"], "evidence_count": record["evidence_count"],
                       "namespace_counts": record["namespace_counts"], "outcome_counts": record["outcome_counts"],
                       "unresolved_plans": record["unresolved_plans"], "failed_attempts": record["failed_attempts"],
                       'quarantined_reports':record['quarantined_reports'],'evidence_admission':record['evidence_admission'],
                       "read_stats": record["read_stats"], 'cache_stats': record.get('cache_stats', {'mode': 'disabled'})}
            if args.report:
                record["engine_version"] = __version__
                record["implementation_sha256"] = implementation_digest()
                summary.update(save_report(store, record))
            elif args.view:
                summary.update(save_current_library(store, record))
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0
        if args.command == 'library-performance':
            record = benchmark_library(store, cards, args.repeats)
            record['engine_version'], record['implementation_sha256'] = __version__, implementation_digest()
            print(json.dumps({**record, **save_report(store, record)}, indent=2))
            return 0
        if args.command == "research-scan":
            signals = [s.strip() for s in args.signals.split(",") if s.strip()] if args.signals else None
            record = scan_research(category=args.category, limit=args.limit, signals=signals)
            record["engine_version"] = __version__
            record["implementation_sha256"] = implementation_digest()
            print(json.dumps({"registry_rows": record["registry_rows"], "selected": len(record["selected_entries"]),
                              "metadata_bytes": record["metadata_bytes"], **save_report(store, record)}, indent=2))
            return 0
        if args.command in {"demo", "run"}:
            config = BacktestConfig(cost_bps=args.cost_bps, borrow_bps_annual=args.borrow_bps, horizon=args.horizon,
                                     portfolio_method=args.portfolio_method, max_asset_weight=args.max_asset_weight)
            config.validate()
            if args.command == "demo":
                panel = synthetic_panel(args.days, args.assets, args.seed)
                identity = {"provider": "synthetic", "seed": args.seed, "days": args.days, "assets": args.assets}
            else:
                panel, identity = load_csv_input(args)
            record = evaluate(panel, compute_factors(panel), config)
            cutoff = int(panel.close.index.searchsorted(pd.Timestamp(record["split_date"])))
            record["development_data_audit"] = audit_panel(prefix_panel(panel, cutoff), config)
            record["data_identity"] = identity
            record["engine_version"] = __version__
            source_hash = hashlib.sha256()
            for source_file in sorted(Path(__file__).parent.glob("*.py")):
                source_hash.update(source_file.name.encode())
                source_hash.update(source_file.read_bytes())
            record["implementation_sha256"] = source_hash.hexdigest()
            record["runtime"] = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}
            paths = save_report(store, record, cards)
            print(json.dumps({"kind": record["kind"], "evaluated_factors": len(record["factors"]), **paths}, indent=2))
        elif args.command == "benchmark":
            record = fetch_benchmark()
            print(json.dumps({"kind": record["kind"], "download_bytes": record["download_bytes"],
                              **save_report(store, record)}, indent=2))
        elif args.command == 'source-verify':
            record = verify_official_source_readers()
            record['engine_version'] = __version__
            print(json.dumps({'files_checked': record['files_checked'], 'maximum_numeric_difference': record['maximum_numeric_difference'],
                              **save_report(store, record)}, indent=2))
        elif args.command == 'return-performance':
            record = benchmark_return_access(args.days, args.assets, args.repeats)
            print(json.dumps({'median_seconds_per_read': record['median_seconds_per_read'], 'speedup': record['speedup'],
                              'tracemalloc_peak_bytes': record['tracemalloc_peak_bytes'], **save_report(store, record)}, indent=2))
        elif args.command == 'return-precision':
            panel, metadata = fetch_industry_panel(args.start, args.end, portfolio_count=args.industries, return_basis='source')
            record = inspect_return_precision(panel)
            record['data_identity'] = metadata
            print(json.dumps({'maximum_daily_return_error': record['maximum_daily_return_error'],
                              'path_comparison': record['path_comparison'], **save_report(store, record)}, indent=2))
        elif args.command == 'path-performance':
            record = benchmark_path_calculation(args.days, args.assets, args.repeats)
            print(json.dumps({'median_seconds': record['median_seconds'], 'speedup': record['speedup'],
                              'traced_peak_reduction_fraction': record['traced_peak_reduction_fraction'],
                              'comparison': record['comparison'], **save_report(store, record)}, indent=2))
        elif args.command == 'source-performance':
            record = benchmark_source_reader(args.repeats)
            record['engine_version'] = __version__
            print(json.dumps({'speedup': record['speedup'], 'traced_peak_reduction_fraction': record['traced_peak_reduction_fraction'],
                              'maximum_numeric_difference': record['maximum_numeric_difference'], **save_report(store, record)}, indent=2))
        elif args.command == "calendar-performance":
            record = benchmark_calendar_regression(args.assets, args.repeats)
            record['engine_version'] = __version__
            print(json.dumps({'speedup': record['speedup'], 'maximum_numeric_difference': record['maximum_numeric_difference'],
                              **save_report(store, record)}, indent=2))
        elif args.command == "performance":
            record = benchmark_engine(args.days, args.assets, args.repeats)
            print(json.dumps({"median_seconds": record["median_seconds"], **save_report(store, record)}, indent=2))
        elif args.command == "ledger-performance":
            record = benchmark_beta_ledger(args.repeats)
            print(json.dumps({"median_seconds": record["median_seconds"], "speedup": record["speedup"],
                              "maximum_numeric_difference": record["maximum_numeric_difference"], **save_report(store, record)}, indent=2))
        elif args.command == 'seasonality-performance':
            record = benchmark_seasonality()
            record.update(engine_version=__version__, implementation_sha256=implementation_digest())
            print(json.dumps({'seconds_median':record['seconds_median'], 'speedup':record['speedup'],
                              'tracemalloc_peak_bytes':record['tracemalloc_peak_bytes'], **save_report(store,record)}, indent=2))
        elif args.command == 'seasonality-study':
            protocol = seasonality_protocol(args.bootstrap_repeats)
            monthly, identity = fetch_seasonality_inputs()
            _, fingerprint = pack_inputs(monthly)
            identity['input_sha256'] = fingerprint
            plan = register_study_plan(store, protocol, seasonality_specs(), identity, '2017-01-01', str(monthly.index[-1].end_time.date()))
            try:
                record = run_seasonality_study(monthly, repeats=args.bootstrap_repeats)
                record.update(data_identity=identity, experiment_plan=plan, engine_version=__version__,
                              implementation_sha256=implementation_digest(),
                              runtime={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__})
                paths = save_report(store,record)
            except Exception as exc:
                record_attempt_failure(store,plan,'seasonality-study',exc,implementation_sha256=implementation_digest())
                raise
            print(json.dumps({'kind':record['kind'],'evaluation_months':len(record['evaluation_months']),
                'primary_interval':record['inference'][protocol['primary_method']]['bands'][6],
                'positive_joint_comparisons':record['positive_joint_comparisons'], **paths},indent=2))
        elif args.command == 'inference-grid-performance':
            record = benchmark_book_grid(args.bootstrap_repeats, args.trials)
            record.update({'engine_version': __version__, 'implementation_sha256': implementation_digest()})
            print(json.dumps({'seconds_median': record['seconds_median'], 'whole_grid_speedup': record['whole_grid_speedup'],
                             'traced_peak_bytes': record['traced_peak_bytes'], **save_report(store, record)}, indent=2))
        elif args.command == 'study-inference':
            if args.report.parent.resolve() != store.root or args.calibration.parent.resolve() != store.root:
                raise ValueError('Source study and calibration context must be in the selected --store.')
            prepared = prepare_study_inference(args.report, args.calibration)
            identity = {'engine_version': __version__, 'implementation_sha256': implementation_digest(),
                        'runtime': {'python': platform.python_version(), 'numpy': np.__version__}}
            saved = save_report(store, {'kind': 'study_inference_sensitivity_protocol',
                'data_kind': prepared['source']['data_kind'], **{k: prepared[k] for k in ('protocol', 'source_reference', 'calibration_reference')}, **identity})
            _, protocol_reference = read_report_reference(saved['json'], 'study_inference_sensitivity_protocol', 128*1024)
            try:
                record = run_study_inference(prepared)
            except (ValueError, RuntimeError, OSError) as exc:
                save_report(store, {'kind': 'study_inference_audit_failure', 'protocol_reference': protocol_reference,
                    'error_type': type(exc).__name__, 'error_summary': str(exc)[:2000], **identity})
                raise
            record.update(identity); record['protocol_reference'] = protocol_reference
            print(json.dumps({'source_run_id': record['source_run_id'], 'method_summary': record['method_summary'], **save_report(store, record)}, indent=2))
        elif args.command == 'studentized-performance':
            record = benchmark_studentized(args.bootstrap_repeats, args.trials)
            record.update({'engine_version': __version__, 'implementation_sha256': implementation_digest()})
            print(json.dumps({'seconds_median': record['seconds_median'], 'equivalent_studentized_speedup': record['equivalent_studentized_speedup'],
                'studentized_to_legacy_time_ratio': record['studentized_to_legacy_time_ratio'], 'maximum_band_difference': record['maximum_band_difference'],
                **save_report(store, record)}, indent=2))
        elif args.command in {'calibrate-sharpe', 'compare-inference'}:
            comparison = args.command == 'compare-inference'
            protocol = (comparison_protocol if comparison else calibration_protocol)(args.trials, args.bootstrap_repeats, args.seed)
            identity = {'engine_version': __version__, 'implementation_sha256': implementation_digest(),
                        'runtime': {'python': platform.python_version(), 'numpy': np.__version__}}
            saved = save_report(store, {'kind': 'sharpe_inference_comparison_protocol' if comparison else 'sharpe_interval_calibration_protocol', 'data_kind': 'synthetic',
                                       'protocol': protocol, **identity})
            protocol_path = Path(saved['json'])
            payload = protocol_path.read_bytes()
            reference = {'file': protocol_path.name, 'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}
            print('Simulation protocol saved: '+str(protocol_path), file=sys.stderr, flush=True)
            try:
                record = (run_inference_comparison if comparison else run_sharpe_calibration)(protocol, progress=lambda s, n, total: print(f'{s}: {n}/{total}', file=sys.stderr, flush=True))
            except (ValueError, RuntimeError, OSError) as exc:
                save_report(store, {'kind': 'inference_comparison_failure' if comparison else 'sharpe_calibration_failure', 'data_kind': 'synthetic',
                    'protocol_reference': reference, 'error_type': type(exc).__name__, 'error_summary': str(exc)[:2000], **identity})
                raise
            record.update(identity)
            record['protocol_reference'] = reference
            compact = {s: {b: {name: v['rates'][name]['rate'] for name in ('null_joint_coverage', 'null_any_joint_positive', 'alternative_first_joint_positive')}
                           for b, v in grid.items()} for s, grid in record['results'].items()}
            print(json.dumps({'kind': record['kind'], 'rate_summary': compact, **save_report(store, record)}, indent=2))
        elif args.command == "calibrate":
            record = calibrate_inference(args.trials, args.bootstrap_repeats)
            record["implementation_sha256"] = implementation_digest()
            print(json.dumps({"results": record["results"], **save_report(store, record)}, indent=2))
        elif args.command == "controls-check":
            record = compare_portfolio_controls()
            record["implementation_sha256"] = implementation_digest()
            print(json.dumps({"results": record["results"], **save_report(store, record)}, indent=2))
        elif args.command == "verify-study":
            record = replay_report(args.report, repeats=args.bootstrap_repeats)
            record["implementation_sha256"] = implementation_digest()
            record["engine_version"] = __version__
            summary = {'paired_intervals_verified':record['paired_intervals_verified'],'monthly_book_rows_verified':record['monthly_book_rows_verified']} if record['kind']=='offline_seasonality_replay' else {'paired_intervals_verified': record['paired_intervals_verified'], 'original_intervals_reproduced': record['original_intervals_reproduced']} if record['kind'] == 'offline_study_inference_replay' else {'trial_rows_checked': record['trial_rows_checked'], 'frozen_bootstrap_spot_checks': record['frozen_bootstrap_spot_checks']} if record['kind'] in {'offline_sharpe_calibration_replay', 'offline_inference_comparison_replay'} else {'positive_joint_comparisons_by_block': record['positive_joint_comparisons_by_block'],
                       'paired_intervals_verified': record['paired_intervals_verified']} if record['kind'] in {'offline_crash_replay', 'offline_momentum_extension_replay', 'offline_factor_mixture_replay', 'offline_size_momentum_replay', 'offline_size_hedge_replay'} else {
                       'block_sensitivity': {k: {field: v[field] for field in ('joint_radius', 'primary_sharpe_difference', 'positive_joint_comparisons')}
                                             for k, v in record['block_sensitivity'].items()}}
            print(json.dumps({'status': record['status'], 'metric_groups_verified': record['metric_groups_verified'],
                              **summary, **save_report(store, record)}, indent=2))
        elif args.command in {"beta-study", "calendar-study", 'path-study'}:
            calendar = args.command == "calendar-study"
            path_study = args.command == 'path-study'
            config_class = PathStudyConfig if path_study else CalendarStudyConfig if calendar else BetaStudyConfig
            config = config_class(args.holdout_start, args.cost_bps, args.borrow_bps,
                                  args.financing_spread_bps, args.bootstrap_repeats)
            config.validate()
            if calendar or path_study:
                panel, factors, metadata = fetch_industry_research_inputs(args.start, args.end, factor_model='ff3', portfolio_count=args.industries, return_basis=args.return_basis)
            else:
                panel, risk_free, metadata = fetch_beta_inputs(args.start, args.end, return_basis=args.return_basis)
            entries, signals = monthly_schedule(panel.close.index, config.holdout_start)
            plan_config = ({**asdict(config), 'study_protocol': path_protocol(args.industries, config)} if path_study else
                           {**asdict(config), 'study_protocol': calendar_protocol(args.industries)} if calendar else asdict(config))
            definitions = path_specs() if path_study else calendar_specs() if calendar else beta_study_specs()
            plan_config['return_basis'] = args.return_basis
            plan_record = register_study_plan(store, plan_config, definitions, metadata,
                                              str(panel.close.index[signals[0]].date()), str(panel.close.index[entries[-1]].date()))
            record = (run_path_study(panel, factors['RF'], config) if path_study else
                      run_calendar_study(panel, factors, config) if calendar else run_beta_study(panel, risk_free, config))
            if path_study and args.verify_previous_arithmetic:
                from .path_reference import scalar_reference_path_measures
                from .path_signals import path_measures
                record['numerical_revision_check'] = compare_path_measures(scalar_reference_path_measures(panel)[0], path_measures(panel)[0])
            record["experiment_plan"] = plan_record
            record["data_identity"] = metadata
            if plan_record["prior_overlapping_holdout_plans"]:
                record["flags"].append("EXPLORATORY_REUSED_HOLDOUT: same source and historical period")
            if plan_record["prior_related_market_holdout_plans"]:
                record["flags"].append("RELATED_MARKET_HISTORY_ALREADY_OBSERVED: this is not independent market history")
            record["engine_version"] = __version__
            record["implementation_sha256"] = implementation_digest()
            record["runtime"] = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}
            print(json.dumps({"kind": record["kind"], "candidate_count": record["candidate_count"],
                              "positive_joint_sharpe_comparisons": record["positive_joint_sharpe_comparisons"],
                              "flags": record["flags"], **save_report(store, record, cards)}, indent=2))
        elif args.command == 'mixture-performance':
            record = benchmark_mixture_allocation(args.months, args.repeats)
            record['engine_version'], record['implementation_sha256'] = __version__, implementation_digest()
            print(json.dumps({**record, **save_report(store, record)}, indent=2))
        elif args.command == 'bootstrap-performance':
            record = benchmark_bootstrap(args.months, args.contrasts, args.bootstrap_repeats, args.trials)
            record['engine_version'], record['implementation_sha256'] = __version__, implementation_digest()
            print(json.dumps({**record, **save_report(store, record)}, indent=2))
        elif args.command == 'hedge-attribution':
            record = audit_hedge_attribution(args.source_report)
            record['engine_version'], record['implementation_sha256'] = __version__, implementation_digest()
            primary = record['books'][record['primary_book']]
            print(json.dumps({'kind': record['kind'], 'primary_book': record['primary_book'],
                'primary_decomposition': primary, **save_report(store, record)}, indent=2))
        elif args.command in {'size-hedge', 'hedge-controls'}:
            controls = args.command == 'hedge-controls'
            if not 99 <= args.bootstrap_repeats <= 4999:
                raise ValueError('Use 99..4999 bootstrap repetitions.')
            if args.source_report.resolve().parent != store.root:
                raise ValueError('Keep the source report in the selected --store so saved references remain portable.')
            monthly, reference, original_identity, source_kind = load_size_input_report(args.source_report)
            identity = {'provider': 'sha256_verified_size_momentum_input_reference',
                'source_scope': original_identity.get('source_scope', 'dartmouth_us_size_momentum_2x3'),
                'research_domain': 'synthetic' if source_kind == 'synthetic' else original_identity.get('research_domain', 'us_equity'),
                'source_data_identity': original_identity, 'input_reference': reference,
                'derived_input_sha256': reference['derived_input_sha256'], 'download_bytes': 0,
                'raw_data_retained': False, 'monthly_inputs_duplicated': False}
            study_protocol, definitions = (control_protocol(), control_specs()) if controls else (hedge_protocol(), hedge_specs())
            plan_record = register_study_plan(store, {'bootstrap_repeats': args.bootstrap_repeats, 'protocol': study_protocol},
                definitions, identity, '2017-01-01', str(monthly.index[-1].end_time.date()))
            record = (run_hedge_controls if controls else run_size_hedge)(monthly, repeats=args.bootstrap_repeats)
            record['input_reference'], record['derived_input_sha256'] = reference, reference['derived_input_sha256']
            record['experiment_plan'], record['data_identity'] = plan_record, identity
            if source_kind == 'synthetic':
                record['data_kind'] = 'synthetic'
            record['engine_version'], record['implementation_sha256'] = __version__, implementation_digest()
            record['runtime'] = {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__}
            if plan_record['prior_overlapping_holdout_plans'] or plan_record['prior_related_market_holdout_plans']:
                record['flags'].append('RELATED_MARKET_HISTORY_ALREADY_OBSERVED: the original source and related US studies overlap evaluation dates')
            print(json.dumps({'kind': record['kind'], 'candidate_count': record['candidate_count'],
                'positive_joint_sharpe_comparisons': record['positive_joint_sharpe_comparisons'],
                'input_reference': reference, **save_report(store, record, cards)}, indent=2))
        elif args.command == 'size-momentum':
            if not 99 <= args.bootstrap_repeats <= 4999:
                raise ValueError('Use 99..4999 bootstrap repetitions.')
            monthly, identity = fetch_size_momentum_inputs()
            _, identity['derived_input_sha256'] = pack_size_inputs(monthly)
            plan_record = register_study_plan(store, {'bootstrap_repeats': args.bootstrap_repeats, 'protocol': size_protocol()},
                size_specs(), identity, '2017-01-01', str(monthly.index[-1].end_time.date()))
            record = run_size_momentum(monthly, repeats=args.bootstrap_repeats)
            record['experiment_plan'], record['data_identity'] = plan_record, identity
            record['engine_version'], record['implementation_sha256'] = __version__, implementation_digest()
            record['runtime'] = {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__}
            if plan_record['prior_overlapping_holdout_plans'] or plan_record['prior_related_market_holdout_plans']:
                record['flags'].append('RELATED_MARKET_HISTORY_ALREADY_OBSERVED: overlapping US market dates')
            print(json.dumps({'kind': record['kind'], 'candidate_count': record['candidate_count'],
                'positive_joint_sharpe_comparisons': record['positive_joint_sharpe_comparisons'],
                'published_mom_audit': record['published_mom_audit'], **save_report(store, record, cards)}, indent=2))
        elif args.command == 'factor-mixture':
            if not 99 <= args.bootstrap_repeats <= 4999:
                raise ValueError('Use 99..4999 bootstrap repetitions.')
            monthly, identity = fetch_monthly_factors()
            _, identity['derived_input_sha256'] = mixture_input_trace(monthly)
            plan_record = register_study_plan(store, {'bootstrap_repeats': args.bootstrap_repeats, 'protocol': mixture_protocol()},
                mixture_specs(), identity, '2017-01-01', str(monthly.index[-1].end_time.date()))
            record = run_factor_mixture(monthly, repeats=args.bootstrap_repeats)
            record['experiment_plan'], record['data_identity'] = plan_record, identity
            record['engine_version'], record['implementation_sha256'] = __version__, implementation_digest()
            record['runtime'] = {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__}
            if plan_record['prior_overlapping_holdout_plans']:
                record['flags'].append('EXPLORATORY_REUSED_HOLDOUT: this published factor source was already evaluated')
            if plan_record['prior_related_market_holdout_plans']:
                record['flags'].append('RELATED_MARKET_HISTORY_ALREADY_OBSERVED: overlapping US market dates')
            print(json.dumps({'kind': record['kind'], 'candidate_count': record['candidate_count'],
                'positive_joint_sharpe_comparisons': record['positive_joint_sharpe_comparisons'],
                'flags': record['flags'], **save_report(store, record, cards)}, indent=2))
        elif args.command == 'momentum-audit':
            record = audit_author_momentum(ca_bundle=args.ca_bundle)
            record['engine_version'], record['implementation_sha256'] = __version__, implementation_digest()
            summary = {g: {k: v for k, v in detail.items() if k not in {'largest_disagreements', 'bound_assumption', 'interpretation'}} for g, detail in record['groups'].items()}
            print(json.dumps({'kind': record['kind'], 'groups': summary, **save_report(store, record)}, indent=2))
        elif args.command == 'momentum-extension':
            config = extension_config(args.bootstrap_repeats)
            config.validate()
            spread, features, identity = fetch_monthly_momentum_inputs()
            _, identity['derived_input_sha256'] = pack_extension_inputs(spread, features)
            plan_record = register_study_plan(store, {**asdict(config), 'protocol': extension_protocol()}, extension_specs(), identity,
                '2017-01-01', str(spread.index[-1].end_time.date()))
            record = run_momentum_extension(spread, features, repeats=args.bootstrap_repeats)
            record['experiment_plan'], record['data_identity'] = plan_record, identity
            record['engine_version'], record['implementation_sha256'] = __version__, implementation_digest()
            record['runtime'] = {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__}
            if plan_record['prior_overlapping_holdout_plans']:
                record['flags'].append('EXPLORATORY_REUSED_HOLDOUT: locally repeated source and dates')
            if plan_record['prior_related_market_holdout_plans']:
                record['flags'].append('RELATED_MARKET_HISTORY_ALREADY_OBSERVED: overlapping historical US market')
            print(json.dumps({'kind': record['kind'], 'candidate_count': record['candidate_count'],
                'positive_joint_sharpe_comparisons': record['positive_joint_sharpe_comparisons'],
                'flags': record['flags'], **save_report(store, record, cards)}, indent=2))
        elif args.command == 'crash-performance':
            record = benchmark_crash_regression(args.months, args.repeats)
            record['engine_version'], record['implementation_sha256'] = __version__, implementation_digest()
            print(json.dumps({**record, **save_report(store, record)}, indent=2))
        elif args.command == 'crash-study':
            config = CrashConfig(calibration_start=args.calibration_start, evaluation_start=args.evaluation_start,
                                 bootstrap_repeats=args.bootstrap_repeats)
            config.validate()
            monthly, features, metadata = fetch_momentum_inputs(ca_bundle=args.ca_bundle)
            plan_config = {**asdict(config), 'protocol': crash_protocol(),
                           'primary_comparison': ['all_firms.dynamic_signed_lag2', 'all_firms.inverse_vol_lag2'],
                           'paired_contrasts': 'Ten nonstatic books versus same-breakpoint static, plus dynamic_signed_lag2 versus inverse_vol_lag2 for both breakpoints'}
            plan_record = register_study_plan(store, plan_config, crash_specs(), metadata,
                str(month_key(config.evaluation_start).start_time.date()), str(monthly.index[-1].end_time.date()))
            record = run_crash_study(monthly, features, config)
            record['experiment_plan'], record['data_identity'] = plan_record, metadata
            record['engine_version'], record['implementation_sha256'] = __version__, implementation_digest()
            record['runtime'] = {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__}
            if plan_record['prior_overlapping_holdout_plans']:
                record['flags'].append('EXPLORATORY_REUSED_HOLDOUT: locally repeated source and dates')
            if plan_record['prior_related_market_holdout_plans']:
                record['flags'].append('RELATED_MARKET_HISTORY_ALREADY_OBSERVED: overlapping historical US market')
            print(json.dumps({'kind': record['kind'], 'candidate_count': record['candidate_count'],
                'positive_joint_sharpe_comparisons': record['positive_joint_sharpe_comparisons'],
                'flags': record['flags'], **save_report(store, record, cards)}, indent=2))
        elif args.command == "volatility-study":
            config = VolatilityConfig(args.holdout_month, args.overlay_cost_bps, args.financing_spread_bps, args.bootstrap_repeats)
            config.validate()
            monthly, variance, metadata = fetch_factor_inputs(args.start_month, args.end_month)
            first = month_key(args.holdout_month).start_time.date().isoformat()
            last = monthly.index[-1].end_time.date().isoformat()
            plan_record = register_study_plan(store, asdict(config), overlay_specs(), metadata, first, last)
            record = run_volatility_study(monthly, variance, config)
            record["experiment_plan"] = plan_record
            record["data_identity"] = metadata
            if plan_record["prior_overlapping_holdout_plans"]:
                record["flags"].append("EXPLORATORY_REUSED_HOLDOUT: this source and period were already evaluated")
            if plan_record["prior_related_market_holdout_plans"]:
                record["flags"].append("RELATED_MARKET_HISTORY_ALREADY_OBSERVED: a different source does not provide independent market history")
            record["engine_version"] = __version__
            record["implementation_sha256"] = implementation_digest()
            record["runtime"] = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}
            print(json.dumps({"kind": record["kind"], "candidate_count": record["candidate_count"],
                              "positive_joint_sharpe_comparisons": record["positive_joint_sharpe_comparisons"],
                              "flags": record["flags"], **save_report(store, record, cards)}, indent=2))
        elif args.command in {"audit", "diagnose"}:
            if args.industry:
                if args.symbols:
                    raise ValueError("--symbols applies only to an existing CSV.")
                panel, metadata = fetch_industry_panel(args.start or "1990-01-01", args.end)
                config = BacktestConfig(warmup=504, universe_mode="research_portfolio")
            elif args.csv:
                panel, metadata = load_csv_input(args)
                config = BacktestConfig()
            else:
                panel = synthetic_panel(args.days, args.assets, args.seed)
                metadata = {"provider": "synthetic", "seed": args.seed, "days": args.days, "assets": args.assets}
                config = BacktestConfig()
            if args.command == "audit":
                record = audit_panel(panel, config)
                record["data_kind"] = "synthetic" if panel.provenance.startswith("SYNTHETIC_ONLY") else config.universe_mode
                record["scope"] = "full_input_descriptive_audit"
            else:
                signals = industry_candidates(panel)[0] if args.industry else compute_factors(panel)
                if args.factors:
                    selected = [value.strip() for value in args.factors.split(",") if value.strip()]
                    missing = set(selected) - set(signals)
                    if not selected or missing:
                        raise ValueError(f"Unknown or empty factor selection: {sorted(missing)}")
                    signals = {name: signals[name] for name in selected}
                boundary = args.holdout_start or ("2018-01-01" if args.industry else None)
                record = signal_diagnostics(panel, signals, config, holdout_start=boundary,
                                             horizons=args.horizons, delays=args.delays,
                                             bootstrap_repeats=args.bootstrap_repeats)
            record["data_identity"] = metadata
            record["engine_version"] = __version__
            record["implementation_sha256"] = implementation_digest()
            record["runtime"] = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}
            print(json.dumps({"kind": record["kind"], **save_report(store, record, cards)}, indent=2))
        elif args.command in {"discover", "industry-study"}:
            if args.command == "industry-study":
                panel, metadata = fetch_industry_panel(args.start, args.end)
                signals, definitions = industry_candidates(panel)
                config = BacktestConfig(cost_bps=args.cost_bps, warmup=504, universe_mode="research_portfolio",
                                         portfolio_method=args.portfolio_method, max_asset_weight=args.max_asset_weight)
                if args.learned_blend:
                    signals, definitions = add_learned_blend(panel, signals, definitions, config)
                plan_record = register_plan(store, panel, config, definitions, metadata, holdout_start=args.holdout_start)
                record = run_discovery(panel, config, candidates=signals, definitions=definitions,
                                       bootstrap_repeats=args.bootstrap_repeats, holdout_start=args.holdout_start)
                record["data_identity"] = metadata
                record["limitations"].extend(metadata["limitations"])
            else:
                if args.csv:
                    panel, metadata = load_csv_input(args)
                else:
                    panel = synthetic_panel(args.days, args.assets, args.seed)
                    metadata = {"provider": "synthetic", "seed": args.seed, "days": args.days, "assets": args.assets}
                config = BacktestConfig(cost_bps=args.cost_bps, portfolio_method=args.portfolio_method,
                                         max_asset_weight=args.max_asset_weight)
                signals, definitions = generate_candidates(panel)
                if args.learned_blend:
                    signals, definitions = add_learned_blend(panel, signals, definitions, config)
                plan_record = register_plan(store, panel, config, definitions, metadata)
                record = run_discovery(panel, config, candidates=signals, definitions=definitions,
                                       bootstrap_repeats=args.bootstrap_repeats)
                record["data_identity"] = metadata
            record["experiment_plan"] = plan_record
            if plan_record["prior_overlapping_holdout_plans"]:
                record["flags"].append("EXPLORATORY_REUSED_HOLDOUT: local prior plans overlap this holdout")
            if plan_record["prior_related_market_holdout_plans"]:
                record["flags"].append("RELATED_MARKET_HISTORY_ALREADY_OBSERVED: related U.S. equity history was previously evaluated")
            record["implementation_sha256"] = implementation_digest()
            record["engine_version"] = __version__
            record["runtime"] = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}
            print(json.dumps({"kind": record["kind"], "selected": record["selected_using_development_only"],
                              "flags": record["flags"], **save_report(store, record, cards)}, indent=2))
        elif args.command == "research":
            source = next((s for s in cards["sources"] if s["id"] == args.source), None)
            if not source:
                raise ValueError("Unknown source ID; use catalog to inspect available U.S. sources.")
            if args.text.stat().st_size > 24_000:
                raise ValueError("Research excerpt exceeds 24,000 bytes.")
            record = draft_research(args.text.read_text(encoding="utf-8"), source, store, args.enable_llm)
            print(json.dumps({"kind": record["kind"], **save_report(store, record)}, indent=2))
        return 0
    except (ValueError, RuntimeError, OSError, zipfile.BadZipFile) as exc:
        print(f"digAlpha: {exc}", file=sys.stderr)
        if plan_record is not None and store is not None:
            try:
                paths = record_attempt_failure(store, plan_record, args.command, exc,
                                                implementation_sha256=implementation_digest())
                print(json.dumps({"failure_record": paths["json"]}), file=sys.stderr)
            except (ValueError, RuntimeError, OSError) as save_error:
                print(f"digAlpha: failure record could not be saved within the existing store constraints: {save_error}", file=sys.stderr)
        return 2
