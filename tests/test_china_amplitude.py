from contextlib import redirect_stdout,redirect_stderr
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import pandas as pd

from digalpha.china_data import (ChinaInputs,fractional_tail,window_features,_series,_metadata,_context,
                                 monthly_schedule,load_china_inputs,inspect_china_sources)
from digalpha.china_amplitude import factor_scores,run_china_amplitude,protocol,definitions,SOURCE
from digalpha.storage import BoundedStore
from digalpha.report import save_report
from digalpha.library import build_library
from digalpha.library_cache import build_library_cached
from digalpha.snapshots import export_snapshot,restore_snapshot
from digalpha.doctor import inspect_store
from digalpha.cli import main


def fixture():
    rng=np.random.default_rng(829); n,m=18,60
    months=pd.period_range('2019-01',periods=n,freq='M')
    dates=[{'signal':str(p.end_time.date()),'entry':str((p+1).start_time.date()),'exit':str((p+2).start_time.date())} for p in months]
    features=np.stack([rng.uniform(.01,.06,(n,m)),rng.normal(0,.015,(n,m)),rng.uniform(.01,.03,(n,m)),rng.normal(0,.05,(n,m))],axis=2)
    return ChinaInputs(dates,[f'SH{600000+i}' for i in range(m)],features,np.ones((n,m),bool),
                       rng.normal(.005,.06,(n,m)),np.zeros((n,m),bool),np.zeros((n,m),bool),
                       {'size':np.exp(rng.normal(15,1,(n,m))),'industry':np.tile(np.arange(m)%5+1,(n,1)),
                        'restricted':np.zeros((n,m))},{'provider':'synthetic','research_domain':'synthetic'},
                       {'synthetic':True,'monthly_intervals':n})


class ChinaMathTests(unittest.TestCase):
    def test_fractional_ties_permutation_and_hand_calculation(self):
        x=np.array([1.,2.,2.,4.]); w=fractional_tail(x,.5)
        np.testing.assert_array_equal(w,[.5,.25,.25,0])
        np.testing.assert_array_equal(fractional_tail(np.ones(5),.2),np.ones(5)/5)
        order=[3,1,0,2]; np.testing.assert_array_equal(fractional_tail(x[order],.5),w[order])

    def test_paper_formula_independent_scalar_and_scale_invariance(self):
        close=np.arange(10.,31.); amp=np.arange(21)/1000+.01
        high=close*(1+amp); low=close.copy(); volume=np.ones(21)
        result,count=window_features(high,low,close,volume)
        self.assertEqual(count,20); self.assertAlmostEqual(result[0],np.mean(amp[1:]))
        expected=sum(amp[-5:])/5-sum(amp[1:6])/5
        self.assertAlmostEqual(result[1],expected)
        np.testing.assert_allclose(window_features(high*7,low*7,close*7,volume)[0],result,atol=1e-15)

    def test_suspension_flat_bars_and_missing_days_do_not_fill_feature_window(self):
        close=np.arange(10.,31.); high=close*1.03; volume=np.ones(21)
        for kind in ('volume','flat','missing'):
            h=high.copy(); v=volume.copy()
            if kind=='volume': v[-1]=0
            elif kind=='flat': h[-1]=close[-1]
            else: h[-1]=np.nan
            values,count=window_features(h,close,close,v)
            self.assertEqual(count,19); self.assertTrue(np.isnan(values).all())

    def test_neutral_residual_orthogonality_against_independent_design(self):
        data=fixture(); f=data.features[0]; size=data.contexts['size'][0]; industry=data.contexts['industry'][0]
        scores=factor_scores(f,size,industry)
        def z(x):
            a,b=np.quantile(x,[.01,.99]); x=np.clip(x,a,b); return (x-x.mean())/x.std()
        x=np.column_stack([np.ones(60),z(np.log(size)),*[(industry==v).astype(float) for v in sorted(set(industry))[1:]],
                           z(f[:,2]),z(f[:,3]),z(f[:,0])])
        np.testing.assert_allclose(x.T@scores['ideal_controls'],0,atol=1e-10)
        self.assertFalse(np.allclose(scores['ideal'],scores['ideal_controls']))

    def test_future_outcomes_cannot_change_signals_and_missing_labels_are_not_filtered(self):
        data=fixture(); a=run_china_amplitude(data,99); data.forward[:]=-.02; b=run_china_amplitude(data,99)
        self.assertEqual(a['signal_sha256'],b['signal_sha256'])
        data.forward[4,2]=np.nan; c=run_china_amplitude(data,99)
        self.assertEqual(a['signal_sha256'],c['signal_sha256']); self.assertEqual(c['dates'][4]['common_universe'],60)
        self.assertEqual(c['dates'][4]['missing_forward_endpoints'],1)
        for name in definitions():
            self.assertIsNone(c['books'][name][4]['rank_ic']); self.assertIsNone(c['books'][name][4]['long_gross'])
            self.assertIsNone(c['summary']['all'][name]['long_gross']['total_return'])
        self.assertEqual(c['inference']['all']['covered_columns'],[])
        for name in definitions():
            self.assertEqual(c['books'][name][5]['cost_proxy']['0'],c['books'][name][5]['long_gross'])
            self.assertIsNone(c['books'][name][5]['cost_proxy']['10'])
        self.assertEqual(c['quality']['unavailable_outcome_months'],1)
        self.assertFalse(c['quality']['promotion_allowed'])
        self.assertEqual(c['data_kind'],'synthetic')

    def test_future_trade_blocks_are_disclosed_without_changing_formed_targets(self):
        data=fixture(); a=run_china_amplitude(data,99); data.entry_bad[:]=True; data.exit_bad[:]=True
        b=run_china_amplitude(data,99)
        self.assertEqual(a['signal_sha256'],b['signal_sha256'])
        for name in definitions():
            self.assertAlmostEqual(b['books'][name][0]['entry_blocked_target_weight'],1)
            self.assertEqual(a['books'][name][0]['long_gross'],b['books'][name][0]['long_gross'])

    def test_monthly_drift_cost_proxy_initial_and_final_trades(self):
        data=fixture(); data.features[:]=data.features[0]; data.contexts['size'][:]=data.contexts['size'][0]
        data.forward[:]=.01
        result=run_china_amplitude(data,99)
        for rows in result['books'].values():
            self.assertAlmostEqual(rows[0]['traded_notional_proxy'],1)
            self.assertAlmostEqual(rows[1]['traded_notional_proxy'],0)
            self.assertAlmostEqual(rows[-1]['traded_notional_proxy'],1.01)
            self.assertAlmostEqual(rows[0]['cost_proxy']['10'],.009)

    def test_signal_time_restrictions_share_one_universe(self):
        data=fixture(); data.contexts['restricted'][:,0:3]=1
        data.contexts['size'][:,3]=np.nan; result=run_china_amplitude(data,99)
        self.assertEqual({r['common_universe'] for r in result['dates']},{56})
        data.contexts['restricted'][:,:30]=1
        blocked=run_china_amplitude(data,99)
        self.assertEqual(len(blocked['dates']),18)
        self.assertEqual({d['status'] for d in blocked['dates']},{'insufficient_signal_universe'})
        self.assertIsNone(blocked['summary']['all']['ideal']['long_gross']['total_return'])

    def test_input_shapes_and_dates_must_be_consistent(self):
        data=fixture(); data.forward=data.forward[:-1]
        with self.assertRaisesRegex(ValueError,'aligned'): run_china_amplitude(data,99)
        data=fixture(); data.dates[2]['entry']=data.dates[2]['signal']
        with self.assertRaisesRegex(ValueError,'timing'): run_china_amplitude(data,99)


class ChinaSourceTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup); self.root=Path(temp.name)

    def source(self,names=2):
        calendar=pd.bdate_range('2019-01-01','2020-10-01'); symbols=[f'SH{600000+i}' for i in range(names)]
        archive=self.root/'inputs.zip'; dates=calendar.strftime('%Y-%m-%d').tolist()
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr('calendars/day.txt','\n'.join(dates))
            z.writestr('instruments/csi500.txt','\n'.join(s+'\t2019-01-01\t2020-08-15' for s in symbols))
            for j,s in enumerate(symbols):
                close=10+np.arange(len(dates))*.01+j
                for field,values in {'close':close,'open':close*1.001,'high':close*1.02,'low':close*.98,'volume':close*1000,
                                     'factor':np.ones(len(close)), 'change':np.r_[np.nan,close[1:]/close[:-1]-1]}.items():
                    z.writestr('features/'+s.lower()+'/'+field+'.day.bin',np.r_[0,values].astype('<f4').tobytes())
        context=self.root/'context'
        for relative,value in [('vars/Base/S_RESTRICT.csv',0),('vars/Base/SW_IND_CODE.csv',10001),('vars/DailyDerived/S_DQ_MV.csv',1e6)]:
            p=context/relative; p.parent.mkdir(parents=True,exist_ok=True)
            pd.DataFrame(value,index=[s[2:]+'.SH' for s in symbols],columns=dates).to_csv(p)
        return archive,context

    def test_zip_projected_csv_loading_never_extracts_or_mutates_external_sources(self):
        archive,context=self.source(); before={p:p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        with patch('zipfile.ZipFile.extractall',side_effect=AssertionError('No extraction')):
            inputs=load_china_inputs(archive,context)
        self.assertEqual(inputs.features.shape[1:],(2,4)); self.assertEqual(inputs.dates[-1]['signal'],'2020-07-31')
        self.assertEqual(inputs.audit['membership_last'],'2020-08-15')
        self.assertEqual(before,{p:p.read_bytes() for p in self.root.rglob('*') if p.is_file()})
        self.assertTrue(all(r['columns_loaded']<len(pd.bdate_range('2019-01-01','2020-10-01')) for r in inputs.identity['context_references']))

    def test_missing_columns_duplicate_rows_bad_feature_offsets_and_membership_overlap(self):
        p=self.root/'bad.csv'; p.write_text('id,2020-01-01\n600000.SH,1\n600000.SH,2\n')
        with self.assertRaisesRegex(ValueError,'Duplicate'): _context(p,['2020-01-01'],['SH600000'])
        with self.assertRaisesRegex(ValueError,'lacks'): _context(p,['2021-01-01'],['SH600000'])
        buffer=io.BytesIO()
        with zipfile.ZipFile(buffer,'w') as z: z.writestr('features/sh600000/close.day.bin',np.array([3.5,1,2],dtype='<f4').tobytes())
        with zipfile.ZipFile(io.BytesIO(buffer.getvalue())) as z:
            with self.assertRaisesRegex(ValueError,'offset'): _series(z,'SH600000','close',10)
        calendar=pd.bdate_range('2019-01-01','2020-01-01')
        buffer=io.BytesIO()
        with zipfile.ZipFile(buffer,'w') as z:
            z.writestr('calendars/day.txt','\n'.join(calendar.strftime('%Y-%m-%d')))
            z.writestr('instruments/csi500.txt','SH600000 2019-01-01 2020-01-01\nSH600000 2019-02-01 2019-03-01')
        with zipfile.ZipFile(io.BytesIO(buffer.getvalue())) as z:
            with self.assertRaisesRegex(ValueError,'Overlapping'): _metadata(z,'csi500')

    def test_cli_audit_requires_no_research_store_and_no_network(self):
        archive,context=self.source(); missing=self.root/'not-created'; output=io.StringIO()
        with redirect_stdout(output),patch('digalpha.network.build_opener',side_effect=AssertionError('No network')):
            code=main(['--store',str(missing),'china-data-audit','--qlib-zip',str(archive),'--context-root',str(context)])
        self.assertEqual(code,0); self.assertFalse(missing.exists())
        self.assertEqual(json.loads(output.getvalue())['historical_symbols'],2)

    def test_china_evidence_remains_scoped_and_cache_and_snapshot_preserve_it(self):
        store=BoundedStore(self.root/'store'); record=run_china_amplitude(fixture(),99); record['universe']='csi500'
        path=save_report(store,record); cards={'sources':[],'factors':[]}
        full=build_library(store,cards); cached=build_library_cached(store,cards)
        self.assertEqual(full,{k:v for k,v in cached.items() if k!='cache_stats'})
        self.assertEqual(full['entry_count'],4); self.assertEqual(full['evidence_count'],12)
        self.assertEqual({e['namespace'] for e in full['entries']},{'synthetic.cn.csi500.amplitude'})
        self.assertTrue(all(v['outcome']=='synthetic_only' for e in full['entries'] for v in e['evidence']))
        self.assertEqual(full['source_catalog'],[SOURCE])
        self.assertEqual(inspect_store(store.root)['status'],'healthy')
        export_snapshot(store,self.root/'snapshot.zip'); restored=restore_snapshot(self.root/'snapshot.zip',self.root/'restored')
        self.assertEqual(restored['health']['status'],'healthy')
        self.assertEqual((Path(restored['destination'])/Path(path['json']).name).read_bytes(),Path(path['json']).read_bytes())

    def call(self,arguments):
        output=io.StringIO(); errors=io.StringIO()
        with redirect_stdout(output),redirect_stderr(errors): code=main(arguments)
        return code,output.getvalue(),errors.getvalue()

    def test_cli_full_study_replay_and_tamper_rejection_without_new_files(self):
        store=self.root/'cli'; args=['--qlib-zip','existing.zip','--context-root','existing-context']
        with patch('digalpha.china_data.load_china_inputs',return_value=fixture()):
            code,out,err=self.call(['--store',str(store),'china-amplitude-study',*args,'--bootstrap-repeats','99'])
            self.assertEqual(code,0,err); report=Path(json.loads(out)['saved']['json'])
            before={p.name:p.read_bytes() for p in store.iterdir() if p.is_file()}
            code,out,err=self.call(['china-amplitude-replay',str(report),*args])
            self.assertEqual(code,0,err); self.assertEqual(json.loads(out)['status'],'matched')
            self.assertEqual(before,{p.name:p.read_bytes() for p in store.iterdir() if p.is_file()})
            record=json.loads(report.read_text(encoding='utf-8')); record['books']['ideal'][0]['long_gross']=.99
            tampered=self.root/'tampered.json'; tampered.write_text(json.dumps(record),encoding='utf-8')
            code,_,err=self.call(['china-amplitude-replay',str(tampered),*args])
            self.assertEqual(code,2); self.assertIn('numerical replay differs',err)
            changed=fixture(); changed.identity['archive']={'sha256':'changed'}
            with patch('digalpha.china_data.load_china_inputs',return_value=changed):
                code,_,err=self.call(['china-amplitude-replay',str(report),*args])
            self.assertEqual(code,2); self.assertIn('hashes changed',err)
        malformed=self.root/'malformed.json'; malformed.write_text(json.dumps({'kind':'china_amplitude_study'}))
        code,_,err=self.call(['china-amplitude-replay',str(malformed),*args])
        self.assertEqual(code,2); self.assertIn('Incomplete',err)

    def test_cli_retains_failed_planned_attempt(self):
        store=self.root/'failed'
        with patch('digalpha.china_data.load_china_inputs',return_value=fixture()),patch('digalpha.china_amplitude.run_china_amplitude',side_effect=ValueError('Forced data failure')):
            code,_,err=self.call(['--store',str(store),'china-amplitude-study','--qlib-zip','existing.zip','--context-root','existing','--bootstrap-repeats','99'])
        self.assertEqual(code,2); self.assertIn('failure_record',err)
        records=[json.loads(p.read_text(encoding='utf-8')) for p in store.glob('run-*.json')]
        self.assertEqual([r['kind'] for r in records],['experiment_attempt_failure'])
        self.assertTrue((store/(records[0]['experiment_plan']['plan_id']+'.json')).is_file())

    def test_cli_actual_loader_to_report_and_replay_on_engineering_zip_fixture(self):
        archive,context=self.source(names=40); store=self.root/'source-study'
        args=['--qlib-zip',str(archive),'--context-root',str(context)]
        code,out,err=self.call(['--store',str(store),'china-amplitude-study',*args,'--bootstrap-repeats','99'])
        self.assertEqual(code,0,err); report=Path(json.loads(out)['saved']['json'])
        record=json.loads(report.read_text(encoding='utf-8'))
        self.assertEqual(record['quality']['complete_outcome_months'],len(record['dates']))
        self.assertEqual(record['data_audit']['endpoint_coverage'][0]['missing_either_open'],0)
        code,out,err=self.call(['china-amplitude-replay',str(report),*args])
        self.assertEqual(code,0,err); self.assertEqual(json.loads(out)['status'],'matched')

    def test_calendar_missing_session_does_not_compress_lookback_or_shift_month_end(self):
        archive,context=self.source()
        with zipfile.ZipFile(archive) as z: content={name:z.read(name) for name in z.namelist()}
        dates=content['calendars/day.txt'].decode().splitlines(); index=dates.index('2019-02-28')
        content['calendars/day.txt']='\n'.join(d for d in dates if d!='2019-02-28').encode()
        for name in content:
            if name.endswith('.bin'):
                raw=np.frombuffer(content[name],dtype='<f4'); content[name]=np.delete(raw,index+1).tobytes()
        with zipfile.ZipFile(archive,'w') as z:
            for name,payload in content.items(): z.writestr(name,payload)
        data=load_china_inputs(archive,context)
        feb=next(i for i,d in enumerate(data.dates) if d['signal']=='2019-02-28')
        self.assertTrue(np.isnan(data.features[feb]).all())
        self.assertEqual(data.audit['calendar_alignment']['context_dates_absent_from_qlib'],['2019-02-28'])
        # Offset indexing still refers to the original ZIP calendar after the missing day.
        self.assertTrue(np.isfinite(data.features[-1]).all())

    def test_inconsistent_context_calendars_fail_before_factor_calculation(self):
        archive,context=self.source(); path=context/'vars/Base/S_RESTRICT.csv'
        frame=pd.read_csv(path,index_col=0); frame.drop(columns=['2019-02-28']).to_csv(path)
        with self.assertRaisesRegex(ValueError,'calendars disagree'): load_china_inputs(archive,context)


if __name__=='__main__': unittest.main()
