from contextlib import redirect_stdout, redirect_stderr
import copy
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

import test_china_amplitude as original
from digalpha.china_basis import classify_returns, bridge_candidate, audit_return_basis
from digalpha.china_data import file_digest, load_china_inputs
from digalpha.china_amplitude import run_china_amplitude
from digalpha.cli import main
from digalpha.library import build_library
from digalpha.library_cache import build_library_cached
from digalpha.library_view import render_library
from digalpha.storage import BoundedStore
from digalpha.report import save_report
from digalpha.snapshots import export_snapshot, restore_snapshot


class BasisMathTests(unittest.TestCase):
    def test_flat_factor_is_ambiguous_not_confirmation_of_either_convention(self):
        code, adjusted, raw=classify_returns([10,11,9.9],[2,2,2],[np.nan,.1,-.1])
        np.testing.assert_array_equal(code,[0,0])
        np.testing.assert_allclose(adjusted,raw)

    def test_action_day_distinguishes_raw_and_adjusted_with_independent_scalar(self):
        close=[10,10.5,11.55]; factor=[1,1.1,1.1]
        raw_first=(10.5/1.1)/10-1
        code,_,_=classify_returns(close,factor,[np.nan,.05,.1])
        np.testing.assert_array_equal(code,[1,0])
        code,_,_=classify_returns(close,factor,[np.nan,raw_first,.1])
        np.testing.assert_array_equal(code,[2,0])
        code,_,_=classify_returns(close,factor,[np.nan,.3,.1])
        np.testing.assert_array_equal(code,[3,0])

    def test_missing_dates_and_nonpositive_factors_are_not_filled(self):
        code,_,_=classify_returns([10,np.nan,20,22],[1,1,1,1],[np.nan,np.nan,1,.1])
        np.testing.assert_array_equal(code,[-1,-1,0])
        code,_,_=classify_returns([10,11],[0,1],[np.nan,.1])
        np.testing.assert_array_equal(code,[-1])

    def test_bridge_recovers_known_scale_without_modifying_or_authorizing_inputs(self):
        reference=np.array([18,20,22,24,26,28],float)
        source=reference.copy()/2; source[3:]/=12
        before=source.copy()
        result=bridge_candidate(source,reference,3)
        self.assertEqual(result['status'],'candidate_only')
        self.assertAlmostEqual(result['post_segment_multiplier'],12)
        self.assertAlmostEqual(result['reference_boundary_ratio'],24/22)
        self.assertFalse(result['application_allowed'])
        np.testing.assert_array_equal(source,before)
        self.assertAlmostEqual(source[3]*result['post_segment_multiplier']/source[2],24/22)

    def test_missing_boundary_reference_is_unresolved_not_zero_overnight_return(self):
        ref=np.array([18,20,22,np.nan,np.nan,np.nan])
        source=[9,10,11,1,1.1,1.2]
        result=bridge_candidate(source,ref,3)
        self.assertEqual(result,{'status':'unresolved','reason':'reference_missing_adjacent_prices'})
        self.assertNotIn('post_segment_multiplier',result)

    def test_reference_with_same_reset_or_inconsistent_scaling_cannot_bridge(self):
        source=np.array([9,10,11,1,1.1,1.2])
        self.assertEqual(bridge_candidate(source,source*2,3)['reason'],'reference_does_not_resolve_scale_change')
        self.assertEqual(bridge_candidate(source,[18,20,22,24,27,28],3)['reason'],'nonconstant_reference_scale')

    def test_short_windows_and_invalid_axes_are_explicit(self):
        self.assertEqual(bridge_candidate([1,1,2,2],[1,1,1,1],2)['reason'],'insufficient_adjacent_window')
        with self.assertRaises(ValueError): bridge_candidate([1,2],[1],1)
        with self.assertRaises(ValueError): bridge_candidate([1,2],[1,2],0)
        with self.assertRaises(ValueError): classify_returns([1],[1],[0])
        with self.assertRaises(ValueError): classify_returns([1,2],[1],[0,1])


class BasisSourceTests(unittest.TestCase):
    def setUp(self):
        self.helper=original.ChinaSourceTests(); self.helper.setUp()
        self.addCleanup(self.helper.doCleanups)
        self.root=self.helper.root

    def source(self,*,truncated=False):
        source,context=self.helper.source(names=40)
        with zipfile.ZipFile(source) as z: content={name:z.read(name) for name in z.namelist()}
        ref_content=dict(content)
        for name,payload in content.items():
            if not name.endswith('.bin'): continue
            raw=np.frombuffer(payload,dtype='<f4').copy()
            if name.endswith('change.day.bin'): raw[101]=np.nan
            elif name.endswith(('close.day.bin','open.day.bin','high.day.bin','low.day.bin','factor.day.bin')):
                close=np.frombuffer(ref_content[name.rsplit('/',1)[0]+'/close.day.bin'],dtype='<f4')
                raw[101:]/=close[101]
            content[name]=raw.tobytes()
        if truncated:
            ref_content['calendars/day.txt']=b'\n'.join(ref_content['calendars/day.txt'].splitlines()[:100])
            for name,payload in list(ref_content.items()):
                if name.endswith('.bin'): ref_content[name]=payload[:101*4]
        reference=self.root/'reference.zip'
        for path,items in ((source,content),(reference,ref_content)):
            with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as z:
                for name,payload in items.items(): z.writestr(name,payload)
        return source,context,reference

    def test_truncated_reference_cannot_bridge_and_sources_remain_unchanged(self):
        source,context,reference=self.source(truncated=True)
        before={p:file_digest(p) for p in self.root.rglob('*') if p.is_file()}
        with patch('zipfile.ZipFile.extractall',side_effect=AssertionError('No extraction')):
            report=audit_return_basis(source,context,reference)
        self.assertEqual(report['bridge_counts'],{'reference_missing_adjacent_prices':40})
        self.assertEqual(report['normalization_boundaries'][0]['reset_symbols'],40)
        self.assertEqual(report['overlap']['close']['unequal_finite_pairs'],0)
        self.assertFalse(report['reference_independence_verified'])
        self.assertEqual(report['research_admission'],'not_granted')
        self.assertEqual(len(report['examples']['bridge']),8)
        self.assertEqual(before,{p:file_digest(p) for p in self.root.rglob('*') if p.is_file()})
        self.assertEqual(report,audit_return_basis(source,context,reference))

    def test_complete_reference_can_identify_candidate_but_does_not_clear_engine_gate(self):
        source,context,reference=self.source()
        report=audit_return_basis(source,context,reference)
        self.assertEqual(report['bridge_counts'],{'constant_scale_on_both_sides':40})
        self.assertGreater(report['overlap']['close']['unequal_finite_pairs'],0)
        self.assertTrue(all(not e['application_allowed'] for e in report['examples']['bridge']))
        with self.assertRaisesRegex(ValueError,'price integrity'): load_china_inputs(source,context)

    def test_same_reference_rejected_and_cumulative_read_budget_enforced(self):
        source,context,reference=self.source()
        with self.assertRaisesRegex(ValueError,'distinct'): audit_return_basis(source,context,source)
        from digalpha.china_data import _series
        def oversized(*args):
            values,_=_series(*args)
            return values,256*1024**2
        with patch('digalpha.china_basis._series',side_effect=oversized):
            with self.assertRaisesRegex(ValueError,'256 MiB'): audit_return_basis(source,context,reference)

    def test_boundary_summary_distinguishes_convention_change_on_action_days(self):
        source,context,reference=self.source()
        with zipfile.ZipFile(source) as z: content={name:z.read(name) for name in z.namelist()}
        prefix='features/sh600000/'
        factor=np.frombuffer(content[prefix+'factor.day.bin'],dtype='<f4').copy()
        factor[61:]*=1.1; factor[151:]*=1.2
        close=np.frombuffer(content[prefix+'close.day.bin'],dtype='<f4').astype(float)
        change=np.frombuffer(content[prefix+'change.day.bin'],dtype='<f4').copy()
        change[151]=(close[151]/factor[151])/(close[150]/factor[150])-1
        content[prefix+'factor.day.bin']=factor.tobytes(); content[prefix+'change.day.bin']=change.tobytes()
        with zipfile.ZipFile(source,'w') as z:
            for name,payload in content.items(): z.writestr(name,payload)
        report=audit_return_basis(source,context,reference)
        self.assertEqual(report['convention_counts']['adjusted_only'],1)
        self.assertEqual(report['convention_counts']['raw_only'],1)
        self.assertEqual(report['convention_counts']['neither_matches'],0)
        boundary=report['normalization_boundaries'][0]
        self.assertEqual(boundary['before']['adjusted_only'],1)
        self.assertEqual(boundary['before']['raw_only'],0)
        self.assertEqual(boundary['from_boundary']['raw_only'],1)
        self.assertEqual(boundary['from_boundary']['adjusted_only'],0)

    def test_reference_missing_value_disagreement_is_not_hidden_by_finite_pair_filter(self):
        source,context,reference=self.source()
        with zipfile.ZipFile(reference) as z: content={name:z.read(name) for name in z.namelist()}
        key='features/sh600000/close.day.bin'
        raw=np.frombuffer(content[key],dtype='<f4').copy(); raw[36]=np.nan; content[key]=raw.tobytes()
        with zipfile.ZipFile(reference,'w') as z:
            for name,payload in content.items(): z.writestr(name,payload)
        report=audit_return_basis(source,context,reference)
        self.assertEqual(report['overlap']['close']['missing_value_disagreements'],1)

    def test_concurrent_reference_change_detected(self):
        source,context,reference=self.source()
        def changed(path):
            if path==reference:
                with path.open('ab') as stream: stream.write(b'changed')
            return file_digest(path)
        with patch('digalpha.china_basis.file_digest',side_effect=changed):
            with self.assertRaisesRegex(ValueError,'changed during'): audit_return_basis(source,context,reference)

    def call(self,args):
        out=io.StringIO(); err=io.StringIO()
        with redirect_stdout(out),redirect_stderr(err): code=main(args)
        return code,out.getvalue(),err.getvalue()

    def test_cli_no_store_by_default_saved_report_and_corrupt_archive_error(self):
        source,context,reference=self.source(truncated=True)
        store=self.root/'store'
        args=['--store',str(store),'china-basis-audit','--qlib-zip',str(source),'--context-root',str(context),'--reference-zip',str(reference)]
        with patch('digalpha.network.build_opener',side_effect=AssertionError('No network')):
            code,out,err=self.call(args)
            self.assertEqual(code,0,err); self.assertFalse(store.exists())
            self.assertEqual(json.loads(out)['research_admission'],'not_granted')
            code,out,err=self.call([*args,'--report'])
            self.assertEqual(code,0,err)
        paths=json.loads(out)['saved']
        self.assertIn('收益字段口径',Path(paths['html']).read_text(encoding='utf-8'))
        source.write_bytes(b'not a zip')
        code,out,err=self.call(args)
        self.assertEqual(code,2); self.assertIn('zip',err.lower())

    def test_cache_library_and_snapshot_preserve_diagnosis_without_promoting_old_results(self):
        source,context,reference=self.source(truncated=True)
        audit=audit_return_basis(source,context,reference)
        store=BoundedStore(self.root/'store'); cards={'sources':[],'factors':[]}
        record=run_china_amplitude(original.fixture(),99)
        record.update(universe='csi500',data_kind='cn_equity_monthly_research_proxy',
                      data_identity={'research_domain':'cn_equity','archive':audit['archive']})
        legacy=save_report(store,record); original_bytes=Path(legacy['json']).read_bytes()
        save_report(store,audit)
        unrelated=copy.deepcopy(audit); unrelated['archive']['sha256']='f'*64; save_report(store,unrelated)
        full=build_library(store,cards)
        self.assertEqual(full['outcome_counts'],{'input_integrity_unverified':12})
        check=full['runs'][Path(legacy['json']).stem]['input_integrity']
        self.assertEqual(len(check['basis_audit_run_ids']),1)
        self.assertEqual(len(full['return_basis_audits']),2)
        self.assertIn('诊断不解除回测阻塞',render_library(full))
        for _ in range(2):
            cached=build_library_cached(store,cards)
            self.assertEqual(full,{k:v for k,v in cached.items() if k!='cache_stats'})
        export_snapshot(store,self.root/'snapshot.zip')
        restored=restore_snapshot(self.root/'snapshot.zip',self.root/'restored')
        self.assertEqual(full,build_library(BoundedStore(Path(restored['destination'])),cards))
        self.assertEqual(Path(legacy['json']).read_bytes(),original_bytes)

    def test_library_rejects_forged_admission_or_invalid_classification_counts(self):
        source,context,reference=self.source(truncated=True)
        report=audit_return_basis(source,context,reference)
        for index,kind in enumerate(('admission','negative','bool','oversized','missing')):
            record=copy.deepcopy(report)
            if kind=='admission': record['research_admission']='approved'
            elif kind=='negative': record['convention_counts']['raw_only']=-1
            elif kind=='bool': record['convention_counts']['raw_only']=True
            elif kind=='oversized': record['convention_counts']['raw_only']=20000001
            else: del record['convention_counts']['raw_only']
            store=BoundedStore(self.root/('invalid-'+str(index))); save_report(store,record)
            with self.assertRaises(ValueError): build_library(store,{'sources':[],'factors':[]})


if __name__=='__main__': unittest.main()
