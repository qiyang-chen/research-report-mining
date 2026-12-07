import dataclasses
import io
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from digalpha.backtest import BacktestConfig, evaluate, quantile_weights, run_segment
from digalpha.benchmarks import parse_french_zip
from digalpha.data import read_panel_csv, synthetic_panel
from digalpha.factors import catalog, compute_factors, neutralize
from digalpha.metrics import rank_ic, return_metrics
from digalpha.report import render_report, save_report
from digalpha.research import draft_research
from digalpha.storage import BoundedStore


def slice_panel(panel, stop):
    return dataclasses.replace(panel, **{name: getattr(panel, name).iloc[:stop].copy()
                                        for name in ("close", "dollar_volume", "market_close", "market_cap", "sector", "eligible")})


class SignalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = synthetic_panel(360, 15, 12)
        cls.factors = compute_factors(cls.panel)

    def test_momentum_formula_and_warmup(self):
        factor = self.factors["momentum_12_2"]
        self.assertTrue(factor.iloc[:252].isna().all().all())
        expected = self.panel.close.iloc[300 - 21] / self.panel.close.iloc[300 - 252] - 1
        np.testing.assert_allclose(factor.iloc[300], expected)

    def test_amihud_formula(self):
        p = self.panel
        expected = (p.returns.abs() / p.dollar_volume).iloc[280:301].mean() * 1e6
        np.testing.assert_allclose(self.factors["amihud_21"].iloc[300], expected)

    def test_future_data_cannot_change_past_signals(self):
        partial = compute_factors(slice_panel(self.panel, 320))
        for name, frame in partial.items():
            pd.testing.assert_frame_equal(frame, self.factors[name].iloc[:320])

    def test_neutralized_scores_orthogonal_to_size_and_sector(self):
        t = self.panel.close.index[300]
        residual = self.factors["momentum_vol_neutral"].loc[t]
        self.assertLess(abs(residual.mean()), 1e-10)
        self.assertLess(abs(residual.dot(np.log(self.panel.market_cap.loc[t]))), 1e-9)
        for _, group in residual.groupby(self.panel.sector.loc[t]):
            self.assertLess(abs(group.sum()), 1e-9)

    def test_library_implementation_matches_catalog(self):
        implemented = {x["id"] for x in catalog()["factors"] if x["status"] == "implemented_research"}
        self.assertEqual(set(self.factors), implemented)

    def test_no_forward_fill_in_returns(self):
        panel = slice_panel(self.panel, 320)
        panel.close.iloc[250, 0] = np.nan
        self.assertTrue(np.isnan(panel.returns.iloc[250, 0]))
        self.assertTrue(np.isnan(panel.returns.iloc[251, 0]))

    def test_beta_uses_matching_market_observations_with_gaps(self):
        panel = slice_panel(self.panel, 320)
        panel.close.iloc[200:203, 0] = np.nan
        factor = compute_factors(panel)["low_beta_252_proxy"]
        paired = pd.concat([panel.returns.iloc[:, 0], panel.market_close.pct_change(fill_method=None)], axis=1)
        paired = paired.iloc[49:301].dropna()
        expected = -paired.iloc[:, 0].cov(paired.iloc[:, 1]) / paired.iloc[:, 1].var()
        self.assertAlmostEqual(factor.iloc[300, 0], expected, places=10)


class BacktestTests(unittest.TestCase):
    def setUp(self):
        self.panel = synthetic_panel(400, 20)
        self.panel.close.loc[:, :] = 100.0
        self.scores = pd.DataFrame(np.tile(np.arange(20), (400, 1)),
                                   index=self.panel.close.index, columns=self.panel.close.columns, dtype=float)
        self.config = BacktestConfig(horizon=1, cost_bps=0, borrow_bps_annual=0,
                                     min_dollar_volume=0, min_market_cap=0)

    def test_next_close_execution_excludes_next_day_jump(self):
        self.panel.close.iloc[253:] = 200
        result = run_segment(self.panel, self.scores, [252], self.config)
        self.assertAlmostEqual(result["periods"][0]["gross_return"], 0)
        self.assertEqual(result["periods"][0]["entry_date"], str(self.panel.close.index[253].date()))

    def test_long_short_pnl_by_hand(self):
        weights = quantile_weights(self.scores.iloc[252])
        self.panel.close.loc[self.panel.close.index[254], weights > 0] = 120
        self.panel.close.loc[self.panel.close.index[254], weights < 0] = 90
        result = run_segment(self.panel, self.scores, [252], self.config)
        self.assertAlmostEqual(result["periods"][0]["gross_return"], 0.15)

    def test_entry_and_final_liquidation_cost(self):
        config = dataclasses.replace(self.config, cost_bps=10)
        period = run_segment(self.panel, self.scores, [252], config)["periods"][0]
        self.assertAlmostEqual(period["turnover"], 2)
        self.assertAlmostEqual(period["net_return"], -0.002)

    def test_short_borrow_fee(self):
        config = dataclasses.replace(self.config, borrow_bps_annual=252)
        period = run_segment(self.panel, self.scores, [252], config)["periods"][0]
        self.assertAlmostEqual(period["borrow_cost"], 0.00005)

    def test_drift_creates_rebalance_trades_even_when_targets_unchanged(self):
        weights = quantile_weights(self.scores.iloc[252])
        self.panel.close.loc[self.panel.close.index[254], weights > 0] = 120
        result = run_segment(self.panel, self.scores, [252, 253, 254], self.config)
        self.assertGreater(result["periods"][1]["turnover"], 0)

    def test_missing_held_exit_is_not_silently_dropped(self):
        self.panel.close.iloc[254, -1] = np.nan
        with self.assertRaisesRegex(ValueError, "held security"):
            run_segment(self.panel, self.scores, [252], self.config)

    def test_execution_ineligibility_is_not_backfilled(self):
        self.panel.eligible.iloc[253, -1] = False
        with self.assertRaisesRegex(ValueError, "ineligible"):
            run_segment(self.panel, self.scores, [252], self.config)

    def test_training_windows_do_not_cross_holdout(self):
        config = dataclasses.replace(self.config, horizon=21)
        result = evaluate(self.panel, {"test": self.scores}, config)
        split = result["split_date"]
        train, holdout = result["factors"]["test"]["train"], result["factors"]["test"]["holdout"]
        self.assertTrue(all(p["exit_date"] < split for p in train["periods"]))
        self.assertTrue(all(p["signal_date"] >= split for p in holdout["periods"]))
        self.assertGreater(result["purged_boundary_windows"], 0)

    def test_ties_do_not_create_artificial_portfolios(self):
        weights = quantile_weights(pd.Series(np.ones(20)))
        self.assertEqual(weights.abs().sum(), 0)

    def test_weights_have_expected_gross_and_net_exposures(self):
        weights = quantile_weights(self.scores.iloc[252])
        self.assertAlmostEqual(weights.sum(), 0)
        self.assertAlmostEqual(weights.abs().sum(), 1)

    def test_noncontiguous_holding_windows_rejected(self):
        with self.assertRaisesRegex(ValueError, "contiguous"):
            run_segment(self.panel, self.scores, [252, 254], self.config)


class DataAndMetricsTests(unittest.TestCase):
    def test_rank_ic(self):
        scores = pd.Series(range(20))
        self.assertAlmostEqual(rank_ic(scores, -scores), -1)
        self.assertIsNone(rank_ic(scores * 0, scores))

    def test_drawdown_includes_initial_nav(self):
        result = return_metrics([-0.1, 0.02], 12)
        self.assertAlmostEqual(result["max_drawdown"], -0.1)

    def test_bankruptcy_is_not_reported_as_positive_nav(self):
        with self.assertRaises(ValueError):
            return_metrics([-1.5, -1.5], 12)

    def test_missing_period_returns_rejected(self):
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            return_metrics([0.01, np.nan], 12)

    def test_csv_round_trip_and_bad_eligibility(self):
        p = synthetic_panel(320, 10)
        frames = []
        for symbol in p.close.columns:
            frames.append(pd.DataFrame({"date": p.close.index, "symbol": symbol,
                "total_return_close": p.close[symbol].to_numpy(), "dollar_volume": p.dollar_volume[symbol].to_numpy(),
                "market_close": p.market_close.to_numpy(), "market_cap": p.market_cap[symbol].to_numpy(),
                "sector": p.sector[symbol].to_numpy(), "eligible": True}))
        frame = pd.concat(frames)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fixture.csv"
            frame.to_csv(path, index=False)
            actual = read_panel_csv(path, "test fixture")
            np.testing.assert_allclose(actual.close, p.close)
            with self.assertRaisesRegex(ValueError, "input limit"):
                read_panel_csv(path, "fixture", max_bytes=1)
            frame["eligible"] = frame["eligible"].astype(object)
            frame.loc[frame.index == 0, "eligible"] = "maybe"
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "eligible"):
                read_panel_csv(path, "fixture")

    def test_french_parser_uses_monthly_percent_units(self):
        text = "Notes\n,Mkt-RF,SMB,HML,RMW,CMA,RF\n202001,1,2,3,4,5,0.1\n202002,-1,0,1,2,3,0.2\n\nAnnual Factors\n2020,99,99,99,99,99,99\n"
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("factors.csv", text)
        frame = parse_french_zip(buffer.getvalue())
        self.assertEqual(len(frame), 2)
        self.assertAlmostEqual(frame.iloc[0]["Mkt-RF"], 0.01)
        self.assertAlmostEqual(frame.iloc[1]["RF"], 0.002)


class StorageAndAssistantTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.store = BoundedStore(self.root)
        self.source = catalog()["sources"][0]

    def test_storage_budget_rejects_without_deleting_records(self):
        store = BoundedStore(self.root, max_bytes=10)
        store.write_bundle({"first.txt": "123456"})
        with self.assertRaisesRegex(ValueError, "budget"):
            store.write_bundle({"second.txt": "123456"})
        self.assertEqual((self.root / "first.txt").read_text(), "123456")
        self.assertFalse((self.root / "second.txt").exists())

    def test_storage_path_escape_rejected(self):
        with self.assertRaises(ValueError):
            self.store.write_bundle({"../escape.txt": "x"})

    def test_storage_never_overwrites_history(self):
        self.store.write_bundle({"first.txt": "old"})
        with self.assertRaises(ValueError):
            self.store.write_bundle({"first.txt": "new"})
        self.assertEqual((self.root / "first.txt").read_text(), "old")

    def test_llm_default_makes_no_request_even_with_key(self):
        with patch.dict(os.environ, {"DIGALPHA_LLM_ENABLED": "1", "DIGALPHA_LLM_API_KEY": "fake"}), \
             patch("digalpha.research.request_bytes") as request:
            result = draft_research("An excerpt.", self.source, self.store)
        request.assert_not_called()
        self.assertEqual(result["kind"], "manual_research_template")

    def test_llm_needs_both_enablers(self):
        with patch.dict(os.environ, {"DIGALPHA_LLM_ENABLED": "0"}), \
             patch("digalpha.research.request_bytes") as request:
            with self.assertRaisesRegex(ValueError, "disabled"):
                draft_research("An excerpt.", self.source, self.store, True)
        request.assert_not_called()

    def test_daily_budget_and_reservations(self):
        for _ in range(3):
            self.store.reserve_llm_call("2026-12-01")
        with self.assertRaisesRegex(ValueError, "budget"):
            self.store.reserve_llm_call("2026-12-01")
        self.store.reserve_llm_call("2026-12-02")

    def test_llm_mock_validated_but_never_executes_formula(self):
        proposal = {"hypothesis": "test", "formula": "raise RuntimeError('must remain inert')",
                    "required_fields": ["close"], "risks": [], "improvements": [], "evidence_location": "p1"}
        envelope = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(proposal)}}]}
        with patch.dict(os.environ, {"DIGALPHA_LLM_ENABLED": "1", "DIGALPHA_LLM_API_KEY": "fake-test-key", "DIGALPHA_LLM_MODEL": "test"}), \
             patch("digalpha.research.request_bytes", return_value=json.dumps(envelope).encode()) as request:
            result = draft_research("test excerpt", self.source, self.store, True)
        self.assertEqual(result["status"], "needs_review")
        sent = json.loads(request.call_args.kwargs["data"])
        self.assertEqual(sent["max_completion_tokens"], 1500)

    def test_bad_llm_response_stays_reserved_and_is_rejected(self):
        with patch.dict(os.environ, {"DIGALPHA_LLM_ENABLED": "1", "DIGALPHA_LLM_API_KEY": "fake", "DIGALPHA_LLM_MODEL": "test"}), \
             patch("digalpha.research.request_bytes", return_value=b'{"choices": []}'):
            with self.assertRaisesRegex(ValueError, "invalid"):
                draft_research("excerpt", self.source, self.store, True)
        self.assertEqual(json.loads((self.root / "llm_usage.json").read_text())["calls"], 1)

    def test_reports_escape_untrusted_text(self):
        page = render_report({"kind": "<script>alert(1)</script>"})
        self.assertNotIn("<script>", page)
        self.assertIn("&lt;script&gt;", page)

    def test_small_report_has_no_raw_data(self):
        paths = save_report(self.store, {"kind": "test", "metrics": {"n": 1}})
        self.assertEqual(len(list(self.root.glob('run-*'))), 2)
        self.assertEqual((self.root/'.write.lease').stat().st_size, 0)
        self.assertLess(paths["storage_bytes"], 10000)


if __name__ == "__main__":
    unittest.main()
