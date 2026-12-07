from contextlib import redirect_stdout, redirect_stderr
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

import test_china_amplitude as original
from digalpha.china_price_integrity import transition_findings, audit_china_prices, require_price_integrity
from digalpha.china_data import load_china_inputs, file_digest
from digalpha.china_amplitude import run_china_amplitude
from digalpha.china_execution import run_china_execution
from digalpha.cli import main
from digalpha.library import build_library
from digalpha.library_cache import build_library_cached
from digalpha.library_view import render_library
from digalpha.storage import BoundedStore
from digalpha.report import save_report
from digalpha.snapshots import export_snapshot, restore_snapshot


class TransitionTests(unittest.TestCase):
    def test_reset_signature_matches_independent_scalar_example(self):
        close=[7.414076805114746,1.,.9968288540840149]
        findings,coverage=transition_findings(close,[.7829014063,.1057082415,.1057082489],[0,np.nan,-.003171219])
        self.assertEqual(len(findings),1)
        self.assertEqual(findings[0]['reason'],'normalization_reset_signature')
        self.assertAlmostEqual(findings[0]['implied_return'],1/close[0]-1)
        self.assertEqual(coverage,{'adjacent_priced_pairs':2,'reported_return_comparisons':1})

    def test_large_valid_moves_and_consistent_corporate_action_are_not_clipped(self):
        findings,_=transition_findings([1,2.32841,2.32841],[1,1,2],[np.nan,1.32841,0])
        self.assertEqual(findings,[])

    def test_missing_calendar_days_are_not_compressed(self):
        findings,coverage=transition_findings([10,np.nan,1,1.01],[1,np.nan,.1,.1],[np.nan,np.nan,np.nan,.01])
        self.assertEqual(findings,[])
        self.assertEqual(coverage['adjacent_priced_pairs'],1)

    def test_return_definition_conflict_and_missing_metadata_are_explicit(self):
        findings,_=transition_findings([10,11,12],[1,1,np.nan],[np.nan,.2,np.nan])
        self.assertEqual([r['reason'] for r in findings],['reported_return_inconsistent_with_close_ratio','unverified_price_transition'])
        self.assertIsNone(findings[1]['factor'])
        self.assertEqual(json.loads(json.dumps(findings,allow_nan=False)),findings)

    def test_first_observation_missing_change_is_not_a_transition(self):
        findings,_=transition_findings([1,1.01],[1,1],[np.nan,.01])
        self.assertEqual(findings,[])
        with self.assertRaisesRegex(ValueError,'axis'): transition_findings([1,2],[1],[0,1])


class PriceSourceTests(unittest.TestCase):
    def setUp(self):
        self.helper=original.ChinaSourceTests(); self.helper.setUp()
        self.addCleanup(self.helper.doCleanups)
        self.root=self.helper.root

    def reset_source(self,names=40):
        archive,context=self.helper.source(names)
        with zipfile.ZipFile(archive) as z: content={name:z.read(name) for name in z.namelist()}
        # A newly normalized segment, with all four OHLC prices on the same basis.
        for symbol in range(names):
            prefix=f'features/sh{600000+symbol}/'
            close=np.frombuffer(content[prefix+'close.day.bin'],dtype='<f4').copy()
            scale=1/float(close[101])
            for field in ('close','open','high','low','factor','change'):
                key=prefix+field+'.day.bin'; values=np.frombuffer(content[key],dtype='<f4').copy()
                if field=='change': values[101]=np.nan
                else: values[101:]*=scale
                content[key]=values.tobytes()
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for name,value in content.items(): z.writestr(name,value)
        return archive,context

    def test_audit_hash_bounds_stratified_examples_and_no_external_mutation(self):
        archive,context=self.reset_source()
        before={p:file_digest(p) for p in self.root.rglob('*') if p.is_file()}
        with patch('zipfile.ZipFile.extractall',side_effect=AssertionError('No extraction')):
            audit=audit_china_prices(archive,context)
        self.assertEqual(audit['status'],'blocked')
        self.assertEqual(audit['reason_counts'],{'normalization_reset_signature':40})
        self.assertEqual(audit['issue_symbol_count'],40)
        self.assertEqual(len(audit['examples']),10)
        self.assertTrue(audit['examples_truncated'])
        self.assertEqual(audit['archive']['sha256'],before[archive])
        self.assertEqual(before,{p:file_digest(p) for p in self.root.rglob('*') if p.is_file()})
        self.assertEqual(audit,audit_china_prices(archive,context))

    def test_preflight_blocks_before_context_parse_and_diagnostic_cannot_bypass_engine(self):
        archive,context=self.reset_source()
        with patch('digalpha.china_data._context',side_effect=AssertionError('Preflight should stop first')):
            with self.assertRaisesRegex(ValueError,'price integrity'): load_china_inputs(archive,context)
        data=load_china_inputs(archive,context,include_execution=True,diagnostic_only=True)
        for function in (run_china_amplitude,run_china_execution):
            with self.assertRaisesRegex(ValueError,'price integrity'): function(data,99)

    def test_missing_metadata_does_not_pass(self):
        archive,context=self.helper.source()
        with zipfile.ZipFile(archive) as z: content={name:z.read(name) for name in z.namelist() if not name.endswith('factor.day.bin')}
        with zipfile.ZipFile(archive,'w') as z:
            for name,value in content.items(): z.writestr(name,value)
        audit=audit_china_prices(archive,context)
        self.assertEqual(audit['status'],'blocked')
        self.assertEqual(len(audit['coverage']['missing_metadata']),2)
        with self.assertRaises(ValueError): require_price_integrity(audit)

    def test_passing_check_is_bound_to_source_and_required_for_real_inputs(self):
        archive,context=self.helper.source(names=40)
        data=load_china_inputs(archive,context)
        require_price_integrity(data.audit['price_integrity'],data.identity['archive']['sha256'])
        self.assertFalse(data.audit['price_integrity']['adjustment_bridge_verified'])
        self.assertEqual(data.audit['price_integrity']['status'],'no_detected_conflicts')
        data.identity['archive']['sha256']='f'*64
        with self.assertRaisesRegex(ValueError,'price integrity'): run_china_amplitude(data,99)
        data=original.fixture(); data.identity={'provider':'local','research_domain':'cn_equity','archive':{'sha256':'f'*64}}
        with self.assertRaisesRegex(ValueError,'price integrity'): run_china_amplitude(data,99)

    def call(self,args):
        out=io.StringIO(); err=io.StringIO()
        with redirect_stdout(out),redirect_stderr(err): code=main(args)
        return code,out.getvalue(),err.getvalue()

    def test_cli_read_only_audit_exit_code_and_explicit_saved_blocked_report(self):
        archive,context=self.reset_source()
        store=self.root/'store'; args=['--store',str(store),'china-price-audit','--qlib-zip',str(archive),'--context-root',str(context)]
        with patch('digalpha.network.build_opener',side_effect=AssertionError('No network')):
            code,out,err=self.call(args)
            self.assertEqual(code,2,err); self.assertEqual(json.loads(out)['status'],'blocked')
            self.assertFalse(store.exists())
            code,out,err=self.call([*args,'--report'])
        self.assertEqual(code,2,err); paths=json.loads(out)['saved']
        record=json.loads(Path(paths['json']).read_text(encoding='utf-8'))
        self.assertEqual(record['kind'],'china_price_integrity_audit')
        self.assertIn('价格口径',Path(paths['html']).read_text(encoding='utf-8'))

    def test_legacy_metrics_blocked_with_same_source_audit_cache_and_restore(self):
        archive,context=self.reset_source()
        audit=audit_china_prices(archive,context)
        record=run_china_amplitude(original.fixture(),99); record['universe']='csi500'
        synthetic=copy.deepcopy(record)
        record['data_kind']='cn_equity_monthly_research_proxy'
        record['data_identity']={'research_domain':'cn_equity','archive':audit['archive']}
        store=BoundedStore(self.root/'store'); legacy=save_report(store,record)
        saved=Path(legacy['json']); original_bytes=saved.read_bytes()
        cards={'sources':[],'factors':[]}
        before=build_library(store,cards)
        self.assertEqual(before['outcome_counts'],{'input_integrity_unverified':12})
        self.assertNotIn('metrics',before['entries'][0]['evidence'][0])
        self.assertIn('archived_metrics',before['entries'][0]['evidence'][0])
        save_report(store,synthetic)
        save_report(store,audit)
        # Another archive must not inherit this archive's blocked notice.
        other=copy.deepcopy(record); other['data_identity']['archive']['sha256']='f'*64
        save_report(store,other)
        full=build_library(store,cards)
        self.assertEqual(full['outcome_counts'],{'input_integrity_blocked':12,'input_integrity_unverified':12,'synthetic_only':12})
        for _ in range(2):
            cached=build_library_cached(store,cards)
            self.assertEqual(full,{k:v for k,v in cached.items() if k!='cache_stats'})
        self.assertIn('暂停用于比较',render_library(full))
        self.assertNotIn('rank_ic_mean',render_library({**full,'entries':full['entries'][:1]}))
        self.assertEqual(saved.read_bytes(),original_bytes)
        export_snapshot(store,self.root/'snapshot.zip')
        restored=restore_snapshot(self.root/'snapshot.zip',self.root/'restored')
        recovered=build_library(BoundedStore(Path(restored['destination'])),cards)
        self.assertEqual(full,recovered)

    def test_later_passing_audit_does_not_certify_legacy_computation(self):
        archive,context=self.helper.source(names=40)
        data=load_china_inputs(archive,context); record=run_china_amplitude(data,99); record['universe']='csi500'
        store=BoundedStore(self.root/'store'); cards={'sources':[],'factors':[]}
        save_report(store,record)
        self.assertEqual(build_library(store,cards)['outcome_counts'],{'historical_proxy_unconfirmed':12})
        del record['data_audit']['price_integrity']; save_report(store,record)
        save_report(store,audit_china_prices(archive,context))
        self.assertEqual(build_library(store,cards)['outcome_counts'],{'historical_proxy_unconfirmed':12,'input_integrity_unverified':12})

    def test_gate_rejects_wrong_period_population_or_relaxed_tolerance(self):
        archive,context=self.helper.source(names=40)
        data=load_china_inputs(archive,context)
        for section,key,value in (('scope','last','2099-01-01'),('scope','signal_first','2010-01-01'),
                                  ('coverage','historical_symbols',39),('tolerances','return_absolute',1)):
            changed=copy.deepcopy(data); changed.audit['price_integrity'][section][key]=value
            with self.assertRaisesRegex(ValueError,'price integrity'): run_china_amplitude(changed,99)


if __name__=='__main__': unittest.main()
