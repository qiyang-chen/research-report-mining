from contextlib import redirect_stdout,redirect_stderr
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest.mock import patch

import numpy as np

import test_china_amplitude as original_fixtures
from test_china_amplitude import fixture
from digalpha.china_data import load_china_inputs
from digalpha.china_execution import Ledger,rebalance,formed_targets,run_china_execution,_returns
from digalpha.china_amplitude import run_china_amplitude
from digalpha.china_gaps import gap_audit
from digalpha.cli import main
from digalpha.library import build_library
from digalpha.library_cache import build_library_cached
from digalpha.storage import BoundedStore
from digalpha.report import save_report
from digalpha.snapshots import export_snapshot,restore_snapshot


def execution_fixture():
    data=fixture(); n,m=data.eligible.shape; shape=(n+1,m)
    price=np.exp(np.arange(n+1)[:,None]*.01)*np.linspace(10,20,m)[None,:]
    data.execution={'dates':[d['entry'] for d in data.dates]+[data.dates[-1]['exit']],
                    'open':price,'restriction':np.zeros(shape),'confirmed_suspension':np.zeros(shape,bool),
                    'last_close':price*.999,'last_close_age':np.ones(shape,dtype=int),'gap_code':np.zeros(shape,dtype=np.int8),
                    'alternative_quote_present':np.ones(shape,bool),'status_evidence':'Synthetic explicit status fixture only.'}
    data.audit['missing_feature_symbols']=[]
    return data


class LedgerTests(unittest.TestCase):
    def test_scalar_initial_purchase_and_terminal_fees_include_cash(self):
        state=Ledger(np.zeros(1)); a=rebalance(state,[10],[0],[1],fee_bps=10)
        units=1/(10*1.001)
        self.assertAlmostEqual(state.units[0],units); self.assertAlmostEqual(state.cash,0)
        self.assertAlmostEqual(a['fees'],units*10*.001)
        b=rebalance(state,[12],[0],[0],fee_bps=10)
        self.assertEqual(state.units[0],0); self.assertAlmostEqual(state.cash,units*12*.999)
        self.assertAlmostEqual(_returns([a,b])[0],units*12*.999-1)

    def test_sell_before_buy_cash_scaling_and_blocked_buy_stays_cash(self):
        state=Ledger(np.array([.1,0.]),0.)
        event=rebalance(state,[10,20],[0,1],[0,1],fee_bps=10)
        np.testing.assert_array_equal(state.units,[0,0]); self.assertAlmostEqual(state.cash,.999)
        self.assertAlmostEqual(event['blocked_buy_weight'],1.)
        event=rebalance(state,[10,20],[0,0],[.5,.5],fee_bps=10)
        self.assertGreaterEqual(state.cash,0); self.assertAlmostEqual(event['nav_after'],event['nav_before']-event['fees'])
        self.assertAlmostEqual(state.units[0]*10,state.units[1]*20)

    def test_blocked_sale_retains_units_and_does_not_fund_new_buys(self):
        state=Ledger(np.array([.1,0.]),0.)
        event=rebalance(state,[10,20],[1,0],[0,1],fee_bps=30)
        np.testing.assert_array_equal(state.units,[.1,0]); self.assertEqual(state.cash,0)
        self.assertEqual(event['fees'],0); self.assertAlmostEqual(event['blocked_sell_weight'],1.)

    def test_unknown_held_quote_preserves_ownership_and_recovers_without_rebasing(self):
        state=Ledger(np.array([.1,0.]),.2)
        event=rebalance(state,[np.nan,20],[1,0],[0,1],prior_close=[10,20])
        self.assertIsNone(event['nav_before']); np.testing.assert_array_equal(state.units,[.1,0]); self.assertEqual(state.cash,.2)
        event=rebalance(state,[12,20],[0,0],None)
        self.assertAlmostEqual(event['nav_before'],1.4); self.assertEqual(event['status'],'no_signal')

    def test_confirmed_suspension_can_mark_but_cannot_fill(self):
        state=Ledger(np.array([.1]),0.)
        event=rebalance(state,[np.nan],[1],[0],confirmed_suspension=np.array([True]),prior_close=[10])
        self.assertEqual(event['nav_before'],1); self.assertEqual(event['stale_held'],1)
        self.assertEqual(state.units[0],.1); self.assertEqual(event['fees'],0)
        # A mere restriction flag never authorizes last-close valuation.
        event=rebalance(state,[np.nan],[1],[0],prior_close=[10])
        self.assertIsNone(event['nav_before'])

    def test_unknown_unheld_price_does_not_invalidate_nav_or_redistribute_target(self):
        state=Ledger(np.zeros(2)); event=rebalance(state,[10,np.nan],[0,np.nan],[.5,.5])
        self.assertAlmostEqual(event['nav_after'],1); self.assertAlmostEqual(state.cash,.5)
        np.testing.assert_array_equal(state.units,[.05,0]); self.assertAlmostEqual(event['blocked_buy_weight'],.5)

    def test_terminal_block_remains_wealth_not_realized_cash(self):
        state=Ledger(np.array([.1]),0.); event=rebalance(state,[12],[1],[0],fee_bps=10)
        self.assertAlmostEqual(event['nav_after'],1.2); self.assertEqual(event['cash'],0); self.assertEqual(event['held_count'],1)

    def test_invalid_targets_and_negative_balances_rejected_before_mutation(self):
        state=Ledger(np.zeros(2))
        for target in ([-1,1],[1,1],[np.nan,0],[1]):
            with self.assertRaises(ValueError): rebalance(state,[10,20],[0,0],target)
        self.assertEqual(state.cash,1); np.testing.assert_array_equal(state.units,[0,0])
        with self.assertRaises(ValueError): rebalance(Ledger(np.array([-1.])),[10],[0],[0])
        with self.assertRaises(ValueError): rebalance(state,[10,20],[0,0],[.5,.5],fee_bps=-1)

    def test_randomized_self_financing_identity_and_complete_liquidation(self):
        rng=np.random.default_rng(17); state=Ledger(np.zeros(7))
        for _ in range(60):
            price=rng.uniform(5,50,7); flags=(rng.random(7)<.2).astype(float); weights=rng.dirichlet(np.ones(7))
            before=state.cash+state.units@price
            event=rebalance(state,price,flags,weights,fee_bps=30)
            self.assertAlmostEqual(state.cash+state.units@price,before-event['fees'])
            self.assertGreaterEqual(state.cash,0); self.assertTrue((state.units>=0).all())
        rebalance(state,price,np.zeros(7),np.zeros(7),fee_bps=30)
        np.testing.assert_array_equal(state.units,np.zeros(7))


class ExecutionStudyTests(unittest.TestCase):
    def test_signals_match_old_engine_and_future_quotes_do_not_change_earlier_ledger(self):
        data=execution_fixture(); before=run_china_execution(data,99)
        self.assertEqual(before['signal_sha256'],run_china_amplitude(data,99)['signal_sha256'])
        data.execution['open'][8:]*=2; data.execution['restriction'][8:]=1; data.execution['gap_code'][8:]=6
        after=run_china_execution(data,99)
        self.assertEqual(before['signal_sha256'],after['signal_sha256'])
        for cost in before['books']:
            for name,book in before['books'][cost].items():
                for key,values in book['events'].items(): self.assertEqual(values[:8],after['books'][cost][name]['events'][key][:8])

    def test_audit_hindsight_and_alternative_prices_never_change_execution(self):
        data=execution_fixture(); a=run_china_execution(data,99)
        data.execution['gap_code'][:]=6; data.execution['alternative_quote_present'][:]=False
        data.forward[:]=np.nan; b=run_china_execution(data,99)
        self.assertEqual(a['books'],b['books']); self.assertEqual(a['signal_sha256'],b['signal_sha256'])

    def test_signal_gap_holds_positions_and_returns_include_initial_and_final_fees(self):
        data=execution_fixture(); data.features[5]=np.nan; r=run_china_execution(data,99)
        self.assertEqual(r['books']['10']['ideal']['unavailable_signal_months'],1)
        self.assertEqual(r['books']['10']['ideal']['events']['traded_notional'][5],0)
        for books in r['books'].values():
            for book in books.values():
                self.assertEqual(book['terminal_held_count'],0)
                self.assertAlmostEqual(np.prod(1+np.array(book['returns'])),book['terminal_nav'])
        self.assertFalse(r['quality']['promotion_allowed'])

    def test_unheld_gap_preserves_portfolio_return_but_full_universe_ic_stays_unknown(self):
        data=execution_fixture(); targets,_=formed_targets(data); j=int(np.flatnonzero(targets['ideal'][0]==0)[0])
        data.execution['open'][1,j]=np.nan; data.execution['gap_code'][1,j]=6; data.forward[0,j]=np.nan
        r=run_china_execution(data,99)
        self.assertIsNotNone(r['books']['0']['ideal']['returns'][0])
        self.assertEqual(r['theoretical_reference']['summary']['all']['ideal']['rank_ic']['missing_periods'],1)
        self.assertIsNone(r['books']['0']['equal_weight']['returns'][0])

    def test_held_gap_produces_unknown_months_and_no_false_complete_inference(self):
        data=execution_fixture(); targets,_=formed_targets(data); j=int(np.flatnonzero(targets['ideal'][0]>0)[0])
        data.execution['open'][1,j]=np.nan; data.execution['gap_code'][1,j]=6
        r=run_china_execution(data,99); book=r['books']['0']['ideal']
        self.assertIsNone(book['returns'][0]); self.assertIsNone(book['returns'][1])
        self.assertIsNone(r['summary']['all']['0']['ideal']['returns']['annualized_return'])
        self.assertEqual(book['events']['traded_notional'][1],0)
        self.assertIn(data.symbols[j],[v['symbol'] for v in book['valuation_blockers']])

    def test_gap_counts_bounded_examples_and_causes_do_not_assert_delisting(self):
        data=execution_fixture(); data.execution['gap_code'][:]=5
        report=gap_audit(data,4)
        self.assertEqual(report['missing_endpoint_observations'],18*60*2)
        self.assertLessEqual(len(report['examples']),4); self.assertTrue(report['examples_truncated'])
        self.assertEqual(report['confirmed_delisting_count'],0)
        self.assertIn('after_last_observed_open_not_verified_delisting',report['cause_counts'])
        self.assertEqual(json.loads(json.dumps(report)),report)

    def test_cli_replay_tamper_failure_and_scoped_library_snapshot(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); store=BoundedStore(root/'store'); args=['--qlib-zip','fixture.zip','--context-root','fixture']
            def call(values):
                out=io.StringIO(); err=io.StringIO()
                with redirect_stdout(out),redirect_stderr(err): code=main(values)
                return code,out.getvalue(),err.getvalue()
            data=execution_fixture(); data.execution['gap_code'][1,0]=6; data.execution['open'][1,0]=np.nan
            with patch('digalpha.china_data.load_china_inputs',return_value=data):
                code,out,err=call(['--store',str(store.root),'china-execution-study',*args,'--bootstrap-repeats','99'])
                self.assertEqual(code,0,err); report=Path(json.loads(out)['saved']['json'])
                code,out,err=call(['china-execution-replay',str(report),*args]); self.assertEqual(code,0,err)
                self.assertEqual(json.loads(out)['status'],'matched')
                altered=json.loads(report.read_text(encoding='utf-8')); altered['books']['0']['ideal']['terminal_cash']=99
                bad=root/'bad.json'; bad.write_text(json.dumps(altered),encoding='utf-8')
                code,_,err=call(['china-execution-replay',str(bad),*args]); self.assertEqual(code,2); self.assertIn('differs',err)
                empty=root/'absent'; code,_,err=call(['--store',str(empty),'china-gap-audit',*args])
                self.assertEqual(code,0,err); self.assertFalse(empty.exists())
            cards={'sources':[],'factors':[]}; full=build_library(store,cards); cached=build_library_cached(store,cards)
            self.assertEqual(full,{k:v for k,v in cached.items() if k!='cache_stats'}); self.assertEqual(full['evidence_count'],36)
            self.assertEqual({e['namespace'] for e in full['entries']},{'synthetic.cn.csi500.amplitude.execution'})
            export_snapshot(store,root/'snapshot.zip'); restored=restore_snapshot(root/'snapshot.zip',root/'restored')
            self.assertEqual(restored['health']['status'],'healthy')

    def test_loader_records_quotes_for_former_members_and_optional_vwap_only_as_presence(self):
        helper=original_fixtures.ChinaSourceTests(); helper.setUp()
        try:
            archive,context=helper.source(names=40)
            with zipfile.ZipFile(archive) as z: content={name:z.read(name) for name in z.namelist()}
            content['instruments/csi500.txt']=content['instruments/csi500.txt'].replace(b'SH600000\t2019-01-01\t2020-08-15',b'SH600000\t2019-01-01\t2019-03-15')
            with zipfile.ZipFile(archive,'w') as z:
                for name,value in content.items(): z.writestr(name,value)
            import pandas as pd
            file=context/'vars/Base/S_DQ_VWAP_0930_1000.csv'
            source=pd.read_csv(context/'vars/Base/S_RESTRICT.csv',index_col=0); (source+99).to_csv(file)
            data=load_china_inputs(archive,context,include_execution=True)
            self.assertEqual(data.execution['open'].shape,(len(data.dates)+1,40))
            self.assertTrue(data.execution['alternative_quote_present'].all())
            self.assertEqual(len(data.identity['context_references']),4)
            self.assertFalse(data.execution['confirmed_suspension'].any())
            self.assertFalse(data.eligible[-1,0]); self.assertTrue(np.isfinite(data.execution['open'][-1,0]))
            r=run_china_execution(data,99); self.assertTrue(r['signal_matches_original_engine'])
            output=io.StringIO()
            with redirect_stdout(output):
                code=main(['--store',str(helper.root/'cli'),'china-execution-study','--qlib-zip',str(archive),'--context-root',str(context),'--bootstrap-repeats','99'])
            self.assertEqual(code,0); self.assertTrue(Path(json.loads(output.getvalue())['saved']['json']).is_file())
        finally: helper.doCleanups()


if __name__=='__main__': unittest.main()
