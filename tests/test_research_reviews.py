from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from digalpha.cli import main
from digalpha.doctor import inspect_store
from digalpha.library import build_library
from digalpha.research_budget import collection_usage,CollectionBudgetError,RESERVE
from digalpha.research_inbox import poll_feed,feed_history
from digalpha.research_reviews import (review_template,submit_review,review_history,review_index,
                                      check_review_plan,workflow_toml,TEXT_FIELDS)
from digalpha.snapshots import export_snapshot,restore_snapshot
from digalpha.storage import BoundedStore
from digalpha.workflows import run_workflow,validate_workflow
from test_research_feeds import rss,item


class ReviewTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.root=Path(temp.name); self.store=BoundedStore(self.root/'store')
        self.block_network=patch('digalpha.network.build_opener',side_effect=AssertionError('No network or LLM'))
        self.block_network.start(); self.addCleanup(self.block_network.stop)

    def draft(self,executable=False):
        draft=review_template(self.store,'catalog','us_calendar_seasonality',
                              operation='synthetic_seasonality' if executable else None)
        if executable:
            draft['protocol']['parameters']['bootstrap_repeats']=99
            draft['decision'].update({key:'Engineering test fixture; not a real paper approval.' for key in TEXT_FIELDS})
            draft['decision'].update(status='reviewed',data_status='synthetic',evidence_url='https://example.org/test-method')
        return draft

    def inventory(self): return {p.name:p.read_bytes() for p in self.store.root.iterdir() if p.is_file()}

    def saved_input_draft(self):
        from digalpha.factor_mixture import run_factor_mixture
        from digalpha.report import save_report
        from test_factor_mixture import fixture
        record=run_factor_mixture(fixture(),repeats=99); record['data_kind']='synthetic'
        name=Path(save_report(self.store,record)['json']).name
        draft=review_template(self.store,'catalog','us_value_momentum_everywhere',operation='factor_mixture',input_file=name)
        draft['decision']=self.draft(True)['decision']; draft['protocol']['parameters']['bootstrap_repeats']=99
        return draft,self.store.root/name

    def test_template_is_readonly_and_does_not_infer_formula_or_operation(self):
        before=self.inventory(); draft=self.draft()
        self.assertEqual(self.inventory(),before); self.assertIsNone(draft['protocol'])
        self.assertEqual(draft['decision']['formula'],''); self.assertEqual(draft['decision']['data_status'],'missing')

    def test_missing_data_retained_without_executable_plan_or_factor_promotion(self):
        draft=self.draft(); draft['decision'].update(status='deferred',reviewer='researcher',reason='PIT universe data unavailable.')
        result=submit_review(self.store,draft); self.assertFalse(result['execution_planned'])
        self.assertEqual(review_index(self.store)['entries'][0]['data_status'],'missing')
        with self.assertRaisesRegex(ValueError,'not executable'): check_review_plan(self.store,result['file'])
        self.assertEqual(build_library(self.store,{'sources':[],'factors':[]})['evidence_count'],0)

    def test_idempotent_submission_and_append_only_revision(self):
        draft=self.draft(); first=submit_review(self.store,draft); before=self.inventory()
        self.assertEqual(submit_review(self.store,draft)['new_files'],0); self.assertEqual(before,self.inventory())
        revision=self.draft(); revision['decision'].update(status='rejected',reviewer='reviewer',reason='No testable equity-return hypothesis.')
        second=submit_review(self.store,revision); records,heads=review_history(self.store)
        self.assertEqual(len(records),2); self.assertEqual(records[second['file']]['previous_review'],first['file'])
        self.assertEqual(before[first['file']],self.inventory()[first['file']])
        self.assertEqual(heads[('catalog','us_calendar_seasonality')],second['file'])
        draft['decision']['reason']='stale change'
        with self.assertRaisesRegex(ValueError,'Stale'): submit_review(self.store,draft)

    def test_review_requires_evidence_and_rejects_untrusted_protocols(self):
        draft=self.draft(True)
        for field in TEXT_FIELDS:
            bad=copy.deepcopy(draft); bad['decision'][field]=''
            with self.subTest(field=field),self.assertRaises(ValueError): submit_review(self.store,bad)
        for url in ('file:///etc/passwd','http://example.org','https://user:secret@example.org'):
            bad=copy.deepcopy(draft); bad['decision']['evidence_url']=url
            with self.assertRaises(ValueError): submit_review(self.store,bad)
        for op in ('seasonality_study','shell','verify_study'):
            bad=copy.deepcopy(draft); bad['protocol']['operation']=op
            with self.assertRaises(ValueError): submit_review(self.store,bad)
        bad=copy.deepcopy(draft); bad['protocol']['parameters']['bootstrap_repeats']=True
        with self.assertRaises(ValueError): submit_review(self.store,bad)
        self.assertFalse(list(self.store.root.glob('review-*')))

    def test_contract_change_and_false_synthetic_provenance_blocked(self):
        bad=self.draft(True); bad['protocol']['contract_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'contract changed'): submit_review(self.store,bad)
        bad=self.draft(True); bad['decision']['data_status']='saved_proxy'
        with self.assertRaisesRegex(ValueError,'provenance'): submit_review(self.store,bad)

    def test_feed_revision_invalidates_old_template_but_retains_history(self):
        with patch('digalpha.research_inbox.request_bytes',return_value=rss()): poll_feed(self.store,'nber_ap')
        states,_=feed_history(self.store); paper_id=next(iter(states['nber_ap']['entries']))
        draft=review_template(self.store,'feed',paper_id); first=submit_review(self.store,draft)
        with patch('digalpha.research_inbox.request_bytes',return_value=rss(item(summary='Revised method description'))):
            poll_feed(self.store,'nber_ap')
        with self.assertRaisesRegex(ValueError,'metadata changed'): submit_review(self.store,draft)
        self.assertEqual(len(review_history(self.store)[0]),1); self.assertTrue((self.store.root/first['file']).exists())
        self.assertEqual(review_index(self.store)['entries'][0]['source_status'],'changed')

    def test_listing_many_reviews_parses_feed_history_once(self):
        with patch('digalpha.research_inbox.request_bytes',return_value=rss(item(1),item(2),item(3))):
            poll_feed(self.store,'nber_ap')
        states,_=feed_history(self.store)
        for key in states['nber_ap']['entries']: submit_review(self.store,review_template(self.store,'feed',key))
        with patch('digalpha.research_reviews.feed_history',wraps=feed_history) as reads:
            index=review_index(self.store)
        self.assertEqual(reads.call_count,1); self.assertEqual(len(index['entries']),3)
        self.assertEqual({e['source_status'] for e in index['entries']},{'current'})

    def test_quota_refusal_is_atomic_and_review_bytes_counted(self):
        draft=self.draft(); first=submit_review(self.store,draft); before=self.inventory()
        usage=collection_usage(self.store.root)['used_bytes']
        self.assertEqual(usage,len(before[first['file']]))
        draft=self.draft(); draft['decision']['reason']='new note'
        with patch('digalpha.research_budget.LIMIT',usage+RESERVE),self.assertRaises(CollectionBudgetError):
            submit_review(self.store,draft)
        self.assertEqual(before,self.inventory()); self.assertFalse(list(self.store.root.glob('.pending-*')))

    def test_size_and_history_caps_do_not_delete_existing_reviews(self):
        draft=self.draft(); draft['decision']['reason']='x'*1201
        with self.assertRaises(ValueError): submit_review(self.store,draft)
        first=submit_review(self.store,self.draft()); draft=self.draft(); draft['decision']['reason']='revision'
        with patch('digalpha.research_reviews.MAX_REVIEWS',1),self.assertRaises(ValueError): submit_review(self.store,draft)
        self.assertTrue((self.store.root/first['file']).is_file())

    def test_tampering_and_missing_predecessor_fail_doctor_and_restore_admission(self):
        first=submit_review(self.store,self.draft()); draft=self.draft(); draft['decision']['reason']='revision'
        submit_review(self.store,draft); path=self.store.root/first['file']; original=path.read_bytes()
        path.write_bytes(original+b' ')
        with self.assertRaisesRegex(ValueError,'hash mismatch'): review_history(self.store)
        self.assertIn('research_review_history_invalid',{i['issue'] for i in inspect_store(self.store.root)['issues']})
        with self.assertRaises(ValueError): export_snapshot(self.store,self.root/'broken.zip')
        path.unlink()
        with self.assertRaisesRegex(ValueError,'Missing previous'): review_history(self.store)

    def test_snapshot_preserves_review_history_without_requiring_current_code_or_fresh_polls(self):
        result=submit_review(self.store,self.draft(True)); export_snapshot(self.store,self.root/'archive.zip')
        restored=restore_snapshot(self.root/'archive.zip',self.root/'restored')
        target=BoundedStore(Path(restored['destination']))
        self.assertEqual((target.root/result['file']).read_bytes(),(self.store.root/result['file']).read_bytes())
        with patch('digalpha.research_reviews.implementation_digest',return_value='f'*64):
            self.assertEqual(inspect_store(target.root)['status'],'healthy')
            with self.assertRaisesRegex(ValueError,'Implementation changed'): check_review_plan(target,result['file'])

    def test_changed_configuration_cannot_execute_under_review_binding(self):
        result=submit_review(self.store,self.draft(True)); config=check_review_plan(self.store,result['file'])
        config['steps'][0]['parameters']['seed']=782
        path=self.root/'altered.toml'; path.write_text(workflow_toml(config),encoding='utf-8')
        before=self.inventory()
        with self.assertRaisesRegex(ValueError,'differs'): run_workflow(self.store,path)
        self.assertEqual(before,self.inventory())

    def test_existing_input_hash_and_entire_reference_closure_are_frozen(self):
        draft,path=self.saved_input_draft(); result=submit_review(self.store,draft)
        self.assertEqual(check_review_plan(self.store,result['file'])['steps'][0]['operation'],'factor_mixture')
        record=review_history(self.store)[0][result['file']]
        self.assertIn(path.name,[r['file'] for r in record['plan']['input_references']])
        path.write_bytes(path.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'input closure changed'): check_review_plan(self.store,result['file'])

    def test_saved_synthetic_input_cannot_be_declared_market_proxy(self):
        draft,_=self.saved_input_draft(); draft['decision']['data_status']='saved_proxy'
        with self.assertRaisesRegex(ValueError,'provenance'): submit_review(self.store,draft)
        self.assertFalse(list(self.store.root.glob('review-*')))

    def test_malformed_saved_input_is_rejected_before_review_is_frozen(self):
        draft,path=self.saved_input_draft(); record=json.loads(path.read_bytes())
        record['input_trace']['values'][0][0]=None; path.write_text(json.dumps(record),encoding='utf-8')
        with self.assertRaises(ValueError): submit_review(self.store,draft)
        self.assertFalse(list(self.store.root.glob('review-*')))

    def test_source_update_blocks_already_reviewed_plan(self):
        result=submit_review(self.store,self.draft(True))
        from digalpha.factors import catalog
        changed=copy.deepcopy(catalog())
        next(s for s in changed['sources'] if s['id']=='us_calendar_seasonality')['title']='Changed method version'
        with patch('digalpha.factors.catalog',return_value=changed):
            with self.assertRaisesRegex(ValueError,'metadata changed'): check_review_plan(self.store,result['file'])
            self.assertEqual(review_index(self.store)['entries'][0]['execution_status'],'blocked')

    def test_revision_during_execution_prevents_output_commit(self):
        from digalpha.report import save_report
        from digalpha.workflows import workflow_status
        result=submit_review(self.store,self.draft(True)); config=check_review_plan(self.store,result['file'])
        path=self.root/'race.toml'; path.write_text(workflow_toml(config),encoding='utf-8')
        def changed(store,step,context,input_filename):
            revision=self.draft(); revision['decision'].update(status='deferred',reviewer='reviewer',reason='Method needs recheck.')
            submit_review(self.store,revision)
            return save_report(store,{'kind':'review_test_artifact','workflow_context':context,
                                      'implementation_sha256':context['implementation_sha256']})
        with patch('digalpha.workflows._execute_step',side_effect=changed),self.assertRaisesRegex(RuntimeError,'superseded'):
            run_workflow(self.store,path)
        event=next(self.store.root.glob('workflow-*-0000.json')); job=json.loads(event.read_bytes())['job_id']
        self.assertEqual(workflow_status(self.store,job)['completed_steps'],[])

    def test_superseded_review_is_blocked_and_cannot_be_resumed(self):
        first=submit_review(self.store,self.draft(True)); revision=self.draft()
        revision['decision'].update(status='deferred',reviewer='reviewer',reason='Recheck original timing.')
        submit_review(self.store,revision)
        with self.assertRaisesRegex(ValueError,'superseded'): check_review_plan(self.store,first['file'])

    def test_real_offline_engineering_plan_executes_verifies_resumes_and_archives(self):
        result=submit_review(self.store,self.draft(True)); config=check_review_plan(self.store,result['file'])
        path=self.root/'reviewed.toml'; path.write_text(workflow_toml(config),encoding='utf-8')
        self.assertEqual(validate_workflow(path),config)
        run=run_workflow(self.store,path); self.assertEqual(run['status'],'completed')
        self.assertEqual(run['completed_steps'],['study','verify'])
        resumed=run_workflow(self.store,path,resume=run['job_id']); self.assertEqual(resumed['reused_completed_steps'],2)
        self.assertEqual(inspect_store(self.store.root)['status'],'healthy')
        export_snapshot(self.store,self.root/'completed.zip')
        restored=restore_snapshot(self.root/'completed.zip',self.root/'restored')
        self.assertEqual(restored['health']['status'],'healthy')
        (self.store.root/result['file']).unlink()
        self.assertIn('research_review_history_invalid',{i['issue'] for i in inspect_store(self.store.root)['issues']})

    def test_cli_template_submit_index_plan_and_invalid_missing_store(self):
        output=io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(['--store',str(self.store.root),'research-review-template','--source-type','catalog',
                                   '--source','us_calendar_seasonality']),0)
        self.assertEqual(json.loads(output.getvalue()),self.draft())
        draftfile=self.root/'draft.json'; draftfile.write_text(json.dumps(self.draft(True)),encoding='utf-8'); output=io.StringIO()
        with redirect_stdout(output): self.assertEqual(main(['--store',str(self.store.root),'research-review-submit',str(draftfile)]),0)
        result=json.loads(output.getvalue()); output=io.StringIO()
        with redirect_stdout(output): self.assertEqual(main(['--store',str(self.store.root),'research-review-plan',result['file']]),0)
        path=self.root/'cli.toml'; path.write_text(output.getvalue(),encoding='utf-8')
        self.assertEqual(validate_workflow(path)['research_review'],result['file'])
        output=io.StringIO()
        with redirect_stdout(output): self.assertEqual(main(['--store',str(self.store.root),'research-reviews']),0)
        self.assertEqual(json.loads(output.getvalue())['entries'][0]['execution_status'],'ready')


if __name__=='__main__': unittest.main()
