from contextlib import redirect_stdout,redirect_stderr
import copy
import csv
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

import test_china_quote_contract as fixtures
from digalpha.china_vwap import (native_features,compound_native,load_native_inputs,run_native_study,
    validate_native_summary,input_digest,protocol,definitions)
from digalpha.china_data import load_china_inputs,file_digest,_context
from digalpha.china_amplitude import run_china_amplitude
from digalpha.cli import main
from digalpha.library import build_library
from digalpha.library_cache import build_library_cached
from digalpha.library_view import render_library
from digalpha.storage import BoundedStore
from digalpha.report import save_report
from digalpha.snapshots import export_snapshot,restore_snapshot


class NativeMathTests(unittest.TestCase):
    def test_scalar_reference_and_arbitrary_daily_price_unit_invariance(self):
        low=np.arange(1,21,dtype=float); high=low*(1+np.arange(1,21)/100); volume=np.ones(20)
        r=np.full(20,.01)
        result=native_features(high,low,volume,r)
        expected=[.105,np.mean(np.arange(16,21)/100)-np.mean(np.arange(1,6)/100),0,1.01**20-1]
        np.testing.assert_allclose(result,expected,atol=1e-14)
        scale=np.r_[np.full(10,1.45),np.full(10,.003)]
        np.testing.assert_allclose(result,native_features(high*scale,low*scale,volume,r),atol=1e-14)

    def test_native_compounding_retains_action_adjustment_and_missing_sessions(self):
        self.assertAlmostEqual(compound_native([0,.1,-.05]),.045)
        self.assertTrue(np.isnan(compound_native([.1,np.nan,.2])))
        self.assertTrue(np.isnan(compound_native([.1,-1,.2])))
        with self.assertRaises(ValueError): compound_native([])
        with self.assertRaisesRegex(ValueError,'overflow'): compound_native([1e200,1e200])

    def test_invalid_feature_windows_are_unknown_not_filled_or_clipped(self):
        high=np.full(20,2.); low=np.ones(20); volume=np.ones(20); r=np.zeros(20)
        for field in (high,low,volume,r):
            saved=field[3]; field[3]=np.nan
            self.assertTrue(np.isnan(native_features(high,low,volume,r)).all());field[3]=saved
        with self.assertRaises(ValueError): native_features(high[:-1],low,volume,r)
        volume[1]=0; self.assertTrue(np.isnan(native_features(high,low,volume,r)).all())

    def test_protocol_declares_changed_signal_and_execution_basis(self):
        p=protocol(99)
        self.assertIn('signal-1',p['availability']); self.assertIn('[entry,exit)',p['return_contract'])
        self.assertIn('VWAP',definitions()['ideal']['formula'])
        self.assertNotEqual(p['id'],'cn_ideal_amplitude_v3')


class NativeSourceTests(unittest.TestCase):
    def setUp(self):
        self.helper=fixtures.QuoteSourceTests();self.helper.setUp();self.addCleanup(self.helper.doCleanups)
        self.root=self.helper.root

    def source(self): return self.helper.source()[:2]

    def edit_return(self,context,date,value):
        path=context/fixtures.RETURN_FILE
        with path.open(newline='',encoding='utf-8') as stream: rows=list(csv.reader(stream))
        column=rows[0].index(date); rows[1][column]=value
        with path.open('w',newline='',encoding='utf-8') as stream: csv.writer(stream).writerows(rows)

    def test_legacy_reset_stays_blocked_while_new_adapter_reads_only_invariant_fields(self):
        source,context=self.source(); before={p:file_digest(p) for p in self.root.rglob('*') if p.is_file()}
        with self.assertRaisesRegex(ValueError,'integrity blocked'): load_china_inputs(source,context)
        from digalpha.china_data import _series
        def checked(archive,symbol,field,length):
            self.assertIn(field,{'high','low','volume'}); return _series(archive,symbol,field,length)
        with patch('digalpha.china_vwap._series',side_effect=checked),patch('zipfile.ZipFile.extractall',side_effect=AssertionError('No extraction')):
            inputs=load_native_inputs(source,context)
        report=run_native_study(inputs,99)
        self.assertEqual(report['kind'],'china_vwap_study'); self.assertFalse(report['quality']['promotion_allowed'])
        self.assertGreater(report['quality']['complete_outcome_months'],0)
        with self.assertRaisesRegex(ValueError,'integrity blocked'): run_china_amplitude(inputs,99)
        self.assertEqual(before,{p:file_digest(p) for p in self.root.rglob('*') if p.is_file()})

    def test_signal_ignores_native_return_starting_on_signal_day(self):
        source,context=self.source(); before=load_native_inputs(source,context)
        self.edit_return(context,before.dates[0]['signal'],'0.2')
        after=load_native_inputs(source,context)
        np.testing.assert_array_equal(before.features[0],after.features[0])
        np.testing.assert_array_equal(before.forward[0],after.forward[0])
        self.assertFalse(np.array_equal(before.features[1],after.features[1],equal_nan=True))

    def test_entry_return_included_exit_return_excluded_and_missing_invalidates_month(self):
        source,context=self.source(); before=load_native_inputs(source,context)
        dates=before.dates[0]
        r,_=_context(context/fixtures.RETURN_FILE,[dates['entry'],dates['exit']],before.symbols)
        self.edit_return(context,dates['exit'],'0.2')
        after=load_native_inputs(source,context)
        self.assertEqual(before.forward[0,0],after.forward[0,0])
        self.edit_return(context,dates['entry'],'0.2')
        after=load_native_inputs(source,context)
        self.assertAlmostEqual(after.forward[0,0],(1+before.forward[0,0])*1.2/(1+r[0,0])-1)
        self.edit_return(context,dates['entry'],'')
        after=load_native_inputs(source,context)
        np.testing.assert_array_equal(before.features[0],after.features[0])
        self.assertTrue(np.isnan(after.forward[0,0]))
        report=run_native_study(after,99)
        self.assertEqual(report['dates'][0]['status'],'missing_forward_endpoints')
        self.assertTrue(all(b[0]['rank_ic'] is None for b in report['books'].values()))

    def test_changed_arrays_cannot_reuse_validated_input_digest(self):
        source,context=self.source(); inputs=load_native_inputs(source,context)
        inputs.forward[0,0]+=.01
        with self.assertRaisesRegex(ValueError,'matrices changed'): run_native_study(inputs,99)

    def test_bad_return_direction_and_nonpositive_gross_fail(self):
        source,context=self.source(); inputs=load_native_inputs(source,context)
        self.edit_return(context,inputs.dates[0]['entry'],'-1')
        with self.assertRaisesRegex(ValueError,'Nonpositive'): load_native_inputs(source,context)
        source,context=self.source()
        path=context/fixtures.RETURN_FILE
        with path.open(newline='',encoding='utf-8') as stream: rows=list(csv.reader(stream))
        for row in rows[1:]: row[1:]=['',*row[1:-1]]
        with path.open('w',newline='',encoding='utf-8') as stream: csv.writer(stream).writerows(rows)
        with self.assertRaisesRegex(ValueError,'direction'): load_native_inputs(source,context)

    def test_date_mismatch_and_projection_budget_fail_before_allocation(self):
        source,context=self.source()
        with patch('digalpha.china_vwap.MAX_CELLS',1),patch('digalpha.china_vwap._context',side_effect=AssertionError('No allocation')):
            with self.assertRaisesRegex(ValueError,'6,000,000'): load_native_inputs(source,context)
        path=context/fixtures.PRICE_FILE
        with path.open(newline='',encoding='utf-8') as stream: rows=list(csv.reader(stream))
        for row in rows: del row[60]
        with path.open('w',newline='',encoding='utf-8') as stream: csv.writer(stream).writerows(rows)
        with self.assertRaisesRegex(ValueError,'calendar disagrees'): load_native_inputs(source,context)

    def test_joint_source_change_and_feature_read_budget_are_rejected(self):
        source,context=self.source()
        def changed(path):
            with (context/fixtures.PRICE_FILE).open('ab') as stream: stream.write(b'changed')
            return file_digest(path)
        with patch('digalpha.china_vwap.file_digest',side_effect=changed):
            with self.assertRaisesRegex(ValueError,'joint'): load_native_inputs(source,context)
        source,context=self.source()
        from digalpha.china_data import _series
        def excessive(*args): return _series(*args)[0],256*1024**2+1
        with patch('digalpha.china_vwap._series',side_effect=excessive):
            with self.assertRaisesRegex(ValueError,'256 MiB'): load_native_inputs(source,context)

    def test_invalid_contract_source_identity_and_count_types_cannot_gain_admission(self):
        source,context=self.source(); inputs=load_native_inputs(source,context)
        for key in ('execution','repair','provider','hash','boolean','partition','direction'):
            identity=copy.deepcopy(inputs.identity); audit=copy.deepcopy(inputs.audit); check=audit['native_vwap']
            if key=='execution':check['execution_certified']=True
            elif key=='repair':check['price_repair_applied']=True
            elif key=='provider':identity['provider']='synthetic'
            elif key=='hash':identity['context_references'][0]['sha256']='f'*64
            elif key=='boolean':check['direction']['backward_only']=False
            elif key=='partition':check['direction']['same_pair_comparisons']+=1
            else:check['direction']['forward_only']=0
            with self.assertRaises(ValueError,msg=key):validate_native_summary(identity,audit)

    def call(self,args):
        out=io.StringIO();err=io.StringIO()
        with redirect_stdout(out),redirect_stderr(err): code=main(args)
        return code,out.getvalue(),err.getvalue()

    def test_cli_replay_library_cache_and_snapshot_keep_new_method_separate(self):
        source,context=self.source();store=BoundedStore(self.root/'store'); cards={'sources':[],'factors':[]}
        args=['--store',str(store.root),'china-vwap-study','--qlib-zip',str(source),'--context-root',str(context),'--bootstrap-repeats','99']
        with patch('digalpha.network.build_opener',side_effect=AssertionError('No network')):
            code,out,err=self.call(args); self.assertEqual(code,0,err)
            saved=json.loads(out)['saved'];report=Path(saved['json'])
            code,out,err=self.call(['--store',str(store.root),'china-vwap-replay',str(report),'--qlib-zip',str(source),'--context-root',str(context)])
            self.assertEqual(code,0,err);self.assertEqual(json.loads(out)['status'],'matched')
        self.assertIn('VWAP 排序改写',Path(saved['html']).read_text(encoding='utf-8'))
        full=build_library(store,cards)
        self.assertEqual(full['outcome_counts'],{'historical_proxy_unconfirmed':12})
        for _ in range(2):self.assertEqual(full,{k:v for k,v in build_library_cached(store,cards).items() if k!='cache_stats'})
        self.assertIn('vwap_amplitude',render_library(full))
        export_snapshot(store,self.root/'snapshot.zip'); restored=restore_snapshot(self.root/'snapshot.zip',self.root/'restored')
        self.assertEqual(full,build_library(BoundedStore(Path(restored['destination'])),cards))
        payload=json.loads(report.read_text(encoding='utf-8'));payload['data_audit']['native_vwap']['price_repair_applied']=True
        report.write_text(json.dumps(payload),encoding='utf-8')
        with self.assertRaises(ValueError):build_library_cached(store,cards)


if __name__=='__main__':unittest.main()
