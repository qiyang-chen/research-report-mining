from contextlib import redirect_stdout,redirect_stderr
import copy
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import pandas as pd

import test_china_amplitude as original
import test_china_basis as basis
from digalpha.china_quote_contract import (quote_return_checks,adjustment_checks,quote_range_checks,
    audit_quote_contract,validate_quote_summary,render_quote_contract,PRICE_FILE,RETURN_FILE)
from digalpha.china_data import _context,file_digest
from digalpha.china_amplitude import run_china_amplitude
from digalpha.cli import main
from digalpha.storage import BoundedStore
from digalpha.report import save_report
from digalpha.library import build_library
from digalpha.library_cache import build_library_cached
from digalpha.library_view import render_library
from digalpha.snapshots import export_snapshot,restore_snapshot


class QuoteMathTests(unittest.TestCase):
    def test_direction_uses_same_pairs_despite_unequal_endpoint_availability(self):
        counts,g,_=quote_return_checks([100,110,99,118.8],[.1,-.1,.2,np.nan])
        self.assertEqual(counts['forward_only'],2)
        self.assertEqual(counts['backward_only'],0)
        self.assertEqual(counts['same_pair_comparisons'],2)
        self.assertEqual(counts['forward_price_pairs'],3)
        self.assertEqual(counts['backward_price_pairs'],2)
        np.testing.assert_allclose(g,1)

    def test_backward_direction_and_constant_returns_are_distinguished(self):
        counts,_,_=quote_return_checks([100,110,99,118.8],[np.nan,.1,-.1,.2])
        self.assertEqual(counts['backward_only'],2)
        self.assertEqual(counts['forward_only'],0)
        counts,_,_=quote_return_checks([10,10,10,10],[0,0,0,0])
        self.assertEqual(counts['both_ambiguous'],3)

    def test_action_day_does_not_imply_timestamp_error(self):
        counts,g,_=quote_return_checks([10,5,5.5],[0,.1,np.nan])
        self.assertEqual(counts['neither_raw_match'],1)
        np.testing.assert_allclose(g,[2,1])
        counts,_,_,bad,_=adjustment_checks(g,[1,2,2],[False,False])
        self.assertEqual(counts['ordinary_agreements'],2); self.assertFalse(bad.any())

    def test_factor_ratio_alone_cannot_repair_a_different_share_unit(self):
        # Reference prices halve on a 2-for-1 action. The other source already
        # expresses its old prices in the new share units, with factor unchanged.
        _,g,_=quote_return_checks([10,5,5.5],[0,.1,np.nan])
        counts,_,_,bad,_=adjustment_checks(g,[1,1,1],[False,False])
        self.assertEqual(counts['ordinary_disagreements'],1)
        self.assertTrue(bad[0])
        ranges,_,_,outside=quote_range_checks([10,5,5.5],[5.1,5.1,5.6],[4.9,4.9,5.4],[1,1,1])
        self.assertEqual(ranges['outside_declared_daily_range'],1); self.assertTrue(outside[0])
        self.assertEqual(5/5,1)  # no economic jump in the second source
        self.assertEqual((5*g[0])/5,2)  # blindly applying its factor-ratio "fix" invents one

    def test_missing_dates_are_not_compressed_and_reset_is_separate(self):
        counts,g,_=quote_return_checks([10,np.nan,5,5.5],[0,np.nan,.1,np.nan])
        self.assertEqual(counts['same_pair_comparisons'],0)
        self.assertTrue(np.isnan(g[:2]).all()); self.assertAlmostEqual(g[2],1)
        counts,_,_,bad,reset=adjustment_checks([1,1,np.nan],[1,.1,.1,.1],[True,False,True])
        self.assertEqual(counts['ordinary_comparisons'],1)
        self.assertEqual(counts['resets_with_quote_return_pair'],1)
        self.assertEqual(counts['resets_without_quote_return_pair'],1)
        self.assertFalse(bad.any()); np.testing.assert_array_equal(reset,[True,False,False])

    def test_nonpositive_gross_cannot_become_an_adjustment_factor(self):
        counts,g,_=quote_return_checks([10,10,10],[-1,-1.2,np.nan])
        self.assertEqual(counts['nonpositive_forward_gross'],2)
        self.assertTrue(np.isnan(g).all())

    def test_invalid_axes_and_numeric_overflow_fail_explicitly(self):
        with self.assertRaises(ValueError): quote_return_checks([1,2],[.1,.2])
        with self.assertRaises(ValueError): adjustment_checks([1],[1],[False])
        with self.assertRaises(ValueError): quote_range_checks([1],[1,2],[1],[1])
        with self.assertRaisesRegex(ValueError,'overflow'): quote_return_checks([1e-300,1e300,1e300],[0,0,0])
        with self.assertRaisesRegex(ValueError,'overflow'): adjustment_checks([1],[1e-300,1e300],[False])
        with self.assertRaisesRegex(ValueError,'overflow'): quote_range_checks([1],[1e300],[1e300],[1e-300])


class ProjectedReaderTests(unittest.TestCase):
    def test_batch_assignment_preserves_dates_symbols_nans_and_chunk_boundaries(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'wide.csv'
            codes=[f'{600000+i}.SH' for i in range(300)]
            frame=pd.DataFrame({'2020-01-03':np.arange(300,dtype=float),'2020-01-02':np.arange(300,dtype=float)+.25},index=codes)
            frame.iloc[257,0]=np.nan; frame.iloc[::-1].to_csv(p)
            digest=file_digest(p)
            out,ref=_context(p,['2020-01-02','2020-01-03'],['SH600299','SH600257','SH600001','SZ000001'])
            expected=np.array([[299.25,257.25,1.25,np.nan],[299,np.nan,1,np.nan]])
            np.testing.assert_array_equal(out,expected)
            self.assertEqual(ref['rows_scanned'],300); self.assertEqual(ref['matched_symbols'],3)
            self.assertEqual(ref['missing_symbol_rows'],['SZ000001']); self.assertEqual(file_digest(p),digest)

    def test_rejects_infinite_nonnumeric_and_duplicates_across_chunks(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'bad.csv'
            for value in ('inf','not-a-number'):
                p.write_text('id,2020-01-01\n600000.SH,'+value+'\n')
                with self.assertRaises(ValueError): _context(p,['2020-01-01'],['SH600000'])
            rows=[f'{600000+i}.SH,1' for i in range(256)]+['600000.SH,2']
            p.write_text('id,2020-01-01\n'+'\n'.join(rows))
            with self.assertRaisesRegex(ValueError,'Duplicate'): _context(p,['2020-01-01'],['SH600000'])


class QuoteSourceTests(unittest.TestCase):
    def setUp(self):
        self.helper=basis.BasisSourceTests(); self.helper.setUp(); self.addCleanup(self.helper.doCleanups)
        self.root=self.helper.root

    def source(self,*,missing_prefix=False,range_conflict=False):
        source,context,reference=self.helper.source()
        with zipfile.ZipFile(reference) as z:
            labels=z.read('calendars/day.txt').decode().splitlines()
            prices=[]
            for j in range(40):
                close=np.frombuffer(z.read(f'features/sh{600000+j}/close.day.bin'),dtype='<f4')[1:].astype(float)
                prices.append(close*(1+.005*np.sin(np.arange(len(close))*.9)))
        prices=np.array(prices)
        if range_conflict: prices*=2
        returns=np.column_stack([prices[:,1:]/prices[:,:-1]-1,np.full(40,np.nan)])
        if missing_prefix: prices[:,:30]=np.nan; returns[:,:30]=np.nan
        codes=[f'{600000+j}.SH' for j in range(40)]
        for relative,values in ((PRICE_FILE,prices),(RETURN_FILE,returns)):
            pd.DataFrame(values,index=codes,columns=labels).to_csv(context/relative)
        return source,context,labels

    def test_complete_audit_detects_reset_but_never_applies_bridge(self):
        source,context,_=self.source()
        before={p:file_digest(p) for p in self.root.rglob('*') if p.is_file()}
        with patch('zipfile.ZipFile.extractall',side_effect=AssertionError('No extraction')):
            report=audit_quote_contract(source,context)
        validate_quote_summary(report)
        self.assertEqual(report['normalization_reset_count'],40)
        self.assertEqual(report['adjustment_evidence']['resets_with_quote_return_pair'],40)
        self.assertEqual(report['adjustment_evidence']['ordinary_disagreements'],0)
        self.assertEqual(report['quote_range_evidence']['outside_declared_daily_range'],0)
        self.assertEqual(report['research_admission'],'not_granted')
        self.assertTrue(all(not row['bridge_application_allowed'] for row in report['examples']['reset_evidence']))
        self.assertEqual(report,audit_quote_contract(source,context))
        self.assertEqual(before,{p:file_digest(p) for p in self.root.rglob('*') if p.is_file()})

    def test_observed_coverage_comes_from_values_not_headers(self):
        source,context,labels=self.source(missing_prefix=True)
        report=audit_quote_contract(source,context)
        for key in ('price','return'):
            self.assertEqual(report['observed_coverage'][key]['first_observed'],labels[30])
            self.assertGreater(report['observed_coverage'][key]['all_missing_sessions'],0)
        self.assertLess(report['scope']['first'],labels[30])
        self.assertIn('表头日期不等于实际覆盖',render_quote_contract(report))

    def test_digest_covers_conflicts_beyond_bounded_examples(self):
        source,context,_=self.source(range_conflict=True)
        original_report=audit_quote_contract(source,context)
        path=context/PRICE_FILE
        with path.open(newline='',encoding='utf-8') as stream: rows=list(csv.reader(stream))
        self.assertIn(original_report['scope']['first'],rows[0])
        self.assertIn(original_report['scope']['last'],rows[0])
        symbol='SH'+rows[-1][0].split('.')[0]
        self.assertNotIn(symbol,{row['symbol'] for row in original_report['examples']['range_disagreement']})
        # Scale the final symbol's whole price series. This changes quotes inside
        # the audited window while preserving return ratios and bounded examples.
        # Keep every other row's decimal text intact: a pandas CSV round trip can
        # otherwise change unrelated floats and make a broken test pass.
        rows[-1][1:]=[str(float(value)*1.001) for value in rows[-1][1:]]
        with path.open('w',newline='',encoding='utf-8') as stream: csv.writer(stream).writerows(rows)
        changed=audit_quote_contract(source,context)
        self.assertEqual(len(changed['examples']['range_disagreement']),8)
        self.assertEqual(original_report['examples'],changed['examples'])
        self.assertNotEqual(original_report['evidence_sha256'],changed['evidence_sha256'])

    def test_out_of_scope_quote_changes_source_hash_but_not_diagnostic_digest(self):
        source,context,_=self.source(range_conflict=True)
        original_report=audit_quote_contract(source,context)
        path=context/PRICE_FILE
        with path.open(newline='',encoding='utf-8') as stream: rows=list(csv.reader(stream))
        outside=[i for i,date in enumerate(rows[0][1:],1) if date>original_report['scope']['last']]
        self.assertTrue(outside)
        index=outside[0]; rows[-1][index]=str(float(rows[-1][index])*1.001)
        with path.open('w',newline='',encoding='utf-8') as stream: csv.writer(stream).writerows(rows)
        changed=audit_quote_contract(source,context)
        self.assertNotEqual(original_report['context_references'][0]['sha256'],changed['context_references'][0]['sha256'])
        self.assertEqual(original_report['evidence_sha256'],changed['evidence_sha256'])
        self.assertEqual(original_report['examples'],changed['examples'])

    def test_cell_budget_precedes_large_csv_reads_and_zip_budget_is_enforced(self):
        source,context,_=self.source()
        with patch('digalpha.china_quote_contract.MAX_CELLS',1),patch('digalpha.china_quote_contract._context',side_effect=AssertionError('No allocation')):
            with self.assertRaisesRegex(ValueError,'6,000,000'): audit_quote_contract(source,context)
        from digalpha.china_data import _series
        def oversized(*args):
            data,_=_series(*args); return data,256*1024**2+1
        with patch('digalpha.china_quote_contract._series',side_effect=oversized):
            with self.assertRaisesRegex(ValueError,'256 MiB'): audit_quote_contract(source,context)

    def test_source_change_and_required_csv_date_errors_fail(self):
        source,context,_=self.source()
        def changed(path):
            with path.open('ab') as stream: stream.write(b'changed')
            return file_digest(path)
        with patch('digalpha.china_quote_contract.file_digest',side_effect=changed):
            with self.assertRaisesRegex(ValueError,'changed during'): audit_quote_contract(source,context)
        path=context/RETURN_FILE; frame=pd.read_csv(path,index_col=0); frame.drop(columns=[frame.columns[60]]).to_csv(path)
        with self.assertRaisesRegex(ValueError,'calendar disagrees'): audit_quote_contract(source,context)

    def test_extra_or_reordered_quote_dates_cannot_silently_change_next_session(self):
        source,context,_=self.source()
        path=context/RETURN_FILE; frame=pd.read_csv(path,index_col=0)
        extra=frame.copy(); extra['2019-01-05']=0; extra=extra[sorted(extra.columns)]; extra.to_csv(path)
        with self.assertRaisesRegex(ValueError,'calendar disagrees'): audit_quote_contract(source,context)
        frame.iloc[:,::-1].to_csv(path)
        with self.assertRaisesRegex(ValueError,'chronological'): audit_quote_contract(source,context)

    def test_csv_change_after_individual_read_is_rejected_before_publication(self):
        source,context,_=self.source()
        def changed(path):
            with (context/PRICE_FILE).open('ab') as stream: stream.write(b'changed')
            return file_digest(path)
        with patch('digalpha.china_quote_contract.file_digest',side_effect=changed):
            with self.assertRaisesRegex(ValueError,'joint quote'): audit_quote_contract(source,context)

    def call(self,args):
        out=io.StringIO(); err=io.StringIO()
        with redirect_stdout(out),redirect_stderr(err): code=main(args)
        return code,out.getvalue(),err.getvalue()

    def test_cli_offline_readonly_by_default_and_explicit_report(self):
        source,context,_=self.source(); store=self.root/'store'
        args=['--store',str(store),'china-quote-audit','--qlib-zip',str(source),'--context-root',str(context)]
        with patch('digalpha.network.build_opener',side_effect=AssertionError('No network')):
            code,out,err=self.call(args); self.assertEqual(code,0,err); self.assertFalse(store.exists())
            self.assertEqual(json.loads(out)['llm_calls'],0)
            code,out,err=self.call([*args,'--report']); self.assertEqual(code,0,err)
        saved=json.loads(out)['saved']; self.assertIn('本地 VWAP',Path(saved['html']).read_text(encoding='utf-8'))

    def test_library_cache_snapshot_and_cross_source_linking_do_not_promote(self):
        source,context,_=self.source(); audit=audit_quote_contract(source,context)
        store=BoundedStore(self.root/'store'); cards={'sources':[],'factors':[]}
        record=run_china_amplitude(original.fixture(),99)
        record.update(universe='csi500',data_kind='cn_equity_monthly_research_proxy',
                      data_identity={'research_domain':'cn_equity','archive':audit['archive']})
        legacy=save_report(store,record); payload=Path(legacy['json']).read_bytes()
        save_report(store,audit)
        unrelated=copy.deepcopy(audit); unrelated['archive']['sha256']='f'*64; save_report(store,unrelated)
        full=build_library(store,cards); check=full['runs'][Path(legacy['json']).stem]['input_integrity']
        self.assertEqual(full['outcome_counts'],{'input_integrity_unverified':12})
        self.assertEqual(len(check['related_quote_audit_run_ids']),1)
        self.assertIn('未用于原实验',render_library(full))
        for _ in range(2):
            cached=build_library_cached(store,cards)
            self.assertEqual(full,{k:v for k,v in cached.items() if k!='cache_stats'})
        export_snapshot(store,self.root/'snapshot.zip')
        restored=restore_snapshot(self.root/'snapshot.zip',self.root/'restored')
        self.assertEqual(full,build_library(BoundedStore(Path(restored['destination'])),cards))
        self.assertEqual(Path(legacy['json']).read_bytes(),payload)

    def test_invalid_identity_counts_and_admission_are_rejected(self):
        source,context,_=self.source(); report=audit_quote_contract(source,context)
        for kind in ('admission','archive','reference','universe','negative','boolean','partition','reset','range'):
            bad=copy.deepcopy(report)
            if kind=='admission': bad['research_admission']='approved'
            elif kind=='archive': bad['archive']=None
            elif kind=='reference': bad['context_references'][0]['file']=[]
            elif kind=='universe': bad['universe']=[]
            elif kind=='negative': bad['direction_evidence']['forward_only']=-1
            elif kind=='boolean': bad['direction_evidence']['forward_only']=True
            elif kind=='partition': bad['direction_evidence']['forward_only']+=1
            elif kind=='reset': bad['normalization_reset_count']+=1
            else: bad['quote_range_evidence']['outside_declared_daily_range']=bad['quote_range_evidence']['comparisons']+1
            with self.assertRaises(ValueError,msg=kind): validate_quote_summary(bad)


if __name__=='__main__': unittest.main()
