from contextlib import redirect_stdout
import io
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

from digalpha.cli import main
from digalpha.doctor import inspect_store
from digalpha.report import save_report
from digalpha.research_budget import collection_usage,CollectionBudgetError,STATE_NAME,STATE_LIMIT,RESERVE
from digalpha.research_inbox import poll_feed,research_inbox
from digalpha.research_polling import poll_sources,read_poll_state,polling_status
from digalpha.snapshots import export_snapshot,restore_snapshot
from digalpha.storage import BoundedStore
from test_research_feeds import rss,item


class PollingTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name); self.store=BoundedStore(self.root/'research')

    def poll(self,payload=None):
        with patch('digalpha.research_inbox.request_bytes',return_value=payload or rss()):
            return poll_sources(self.store,['nber_ap'])

    def inventory(self): return {p.name:p.read_bytes() for p in self.store.root.iterdir() if p.is_file()}

    def test_repeat_polls_only_replace_bounded_status_and_keep_immutable_metadata(self):
        result=self.poll(); first=self.inventory()
        self.assertEqual(result['exit_code'],0); self.assertTrue(result['status_saved'])
        self.assertEqual(len(list(self.store.root.glob('feed-*.json'))),1)
        self.assertFalse(list(self.store.root.glob('*.html')))
        for _ in range(8): self.assertEqual(self.poll()['results'][0]['status'],'unchanged')
        after=self.inventory(); self.assertEqual(set(first),set(after))
        self.assertEqual({k:v for k,v in first.items() if k!=STATE_NAME},{k:v for k,v in after.items() if k!=STATE_NAME})
        state=read_poll_state(self.store.root)['feeds']['nber_ap']
        self.assertEqual(state['last_status'],'unchanged'); self.assertIsNotNone(state['last_success_utc'])
        self.assertLess(len(after[STATE_NAME]),STATE_LIMIT)
        self.assertEqual(inspect_store(self.store.root)['status'],'healthy')

    def test_repeated_failures_do_not_create_logs_and_success_keeps_failure_summary(self):
        with patch('digalpha.research_inbox.request_bytes',side_effect=RuntimeError('Network unavailable')):
            for _ in range(20): self.assertEqual(poll_sources(self.store,['nber_ap'])['exit_code'],2)
        self.assertEqual(set(self.inventory()),{STATE_NAME,'.research-poll.lease','.write.lease'})
        state=read_poll_state(self.store.root)['feeds']['nber_ap']
        self.assertEqual(state['total_failures'],20); self.assertEqual(state['consecutive_failures'],20)
        self.assertIsNone(state['last_success_utc']); self.assertEqual(polling_status(self.store.root)['status'],'needs_attention')
        self.poll(); state=read_poll_state(self.store.root)['feeds']['nber_ap']
        self.assertEqual(state['consecutive_failures'],0); self.assertEqual(state['total_failures'],20)
        self.assertEqual(state['last_error'],'Network unavailable')

    def test_subquota_rejects_delta_before_staging_and_leaves_space_for_status(self):
        self.poll(); prior=self.inventory(); usage=collection_usage(self.store.root)['used_bytes']
        with patch('digalpha.research_budget.LIMIT',usage+RESERVE+1):
            result=self.poll(rss(item(summary='Changed abstract')))
        self.assertEqual(result['exit_code'],3); self.assertTrue(result['status_saved'])
        self.assertEqual(result['results'][0]['status'],'blocked_capacity')
        self.assertEqual({k:v for k,v in prior.items() if k!=STATE_NAME},
                         {k:v for k,v in self.inventory().items() if k!=STATE_NAME})
        self.assertFalse(list(self.store.root.glob('.pending-*')))

    def test_capacity_preflight_skips_network_and_fails_closed_if_status_cannot_fit(self):
        self.poll(); before=self.inventory(); usage=collection_usage(self.store.root)['used_bytes']
        with patch('digalpha.research_budget.LIMIT',usage+RESERVE), \
                patch('digalpha.research_inbox.request_bytes',side_effect=AssertionError('no download at capacity')):
            result=poll_sources(self.store,['nber_ap'])
        self.assertEqual(result['exit_code'],3); self.assertTrue(result['status_saved'])
        self.assertFalse(read_poll_state(self.store.root)['feeds']['nber_ap']['network_attempted'])
        before=self.inventory(); self.store.max_bytes=self.store.usage_bytes()
        with patch('digalpha.research_inbox.request_bytes',side_effect=AssertionError('no network')):
            result=poll_sources(self.store,['nber_ap'])
        self.assertEqual(result['exit_code'],3); self.assertFalse(result['status_saved']); self.assertEqual(before,self.inventory())

    def test_quota_includes_old_reports_views_status_and_new_json(self):
        self.poll(); save_report(self.store,{'kind':'research_feed_poll_failure','error':'historical'})
        save_report(self.store,research_inbox(self.store))
        unrelated=save_report(self.store,{'kind':'unrelated','data':'x'*1000})
        before=self.inventory()
        expected=sum(len(value) for name,value in before.items() if name not in
                     {Path(unrelated['json']).name,Path(unrelated['html']).name} and not name.endswith('.lease'))
        self.assertEqual(collection_usage(self.store.root)['used_bytes'],expected)
        with patch('digalpha.research_budget.LIMIT',expected+RESERVE),self.assertRaises(CollectionBudgetError):
            save_report(self.store,research_inbox(self.store))
        self.assertEqual(before,self.inventory())

    def test_atomic_status_replacement_counts_old_plus_new_and_cleans_failed_staging(self):
        self.poll(); before=self.inventory(); text=json.dumps(read_poll_state(self.store.root))
        used=collection_usage(self.store.root)['used_bytes']
        with patch('digalpha.research_budget.LIMIT',used+len(text.encode())-1),self.assertRaises(CollectionBudgetError):
            self.store.replace_derived(STATE_NAME,text)
        self.assertEqual(before,self.inventory())
        with patch.object(Path,'replace',side_effect=OSError('interrupted publication')),self.assertRaises(OSError):
            self.store.replace_derived(STATE_NAME,text)
        self.assertEqual(before,self.inventory())

    def test_legacy_delta_migrates_by_appending_without_rewriting_and_snapshot_roundtrips(self):
        def legacy(store,record,**kwargs): return save_report(store,{**record,'schema_version':1},namespace='feed')
        with patch('digalpha.research_inbox.save_report',side_effect=legacy),patch('digalpha.research_inbox.request_bytes',return_value=rss()):
            first=poll_feed(self.store,'nber_ap')
        original=Path(first['json']).read_bytes(); result=self.poll(rss(item(summary='Revised')))
        newest=json.loads(Path(result['results'][0]['json']).read_bytes())
        self.assertEqual(newest['schema_version'],2)
        self.assertEqual(newest['previous_reference']['file'],Path(first['json']).name)
        self.assertEqual(original,Path(first['json']).read_bytes())
        baseline=research_inbox(self.store); state=read_poll_state(self.store.root)
        archive=self.root/'backup.zip'; export_snapshot(self.store,archive)
        restored=restore_snapshot(archive,self.root/'restored')
        self.assertEqual(restored['health']['status'],'healthy')
        self.assertEqual(baseline,research_inbox(BoundedStore(Path(restored['destination']))))
        self.assertEqual(state,read_poll_state(Path(restored['destination'])))

    def test_worker_lease_rejects_overlap_without_network_or_mutation(self):
        self.poll(); before=self.inventory()
        with self.store.lock('.research-poll.lock'),patch('digalpha.research_inbox.request_bytes',side_effect=AssertionError('overlap')):
            with self.assertRaisesRegex(RuntimeError,'another process'): poll_sources(self.store,['nber_ap'])
        self.assertEqual(before,self.inventory())

    def test_uncommitted_staging_bytes_are_charged_conservatively(self):
        self.poll(); before=collection_usage(self.store.root)['used_bytes']
        pending=self.store.root/('.pending-'+'a'*32); pending.write_bytes(b'partial bytes')
        self.assertEqual(collection_usage(self.store.root)['used_bytes'],before+13)
        self.assertIn('uncommitted_temporary_artifact',{i['issue'] for i in inspect_store(self.store.root)['issues']})

    def test_status_query_is_offline_readonly_and_does_not_create_missing_directory(self):
        missing=self.root/'absent'; output=io.StringIO()
        with redirect_stdout(output): self.assertEqual(main(['--store',str(missing),'research-status']),0)
        self.assertFalse(missing.exists()); self.assertEqual(json.loads(output.getvalue())['status'],'not_checked')
        self.poll(); before=self.inventory()
        with patch('digalpha.research_inbox.request_bytes',side_effect=AssertionError('offline')):
            self.assertEqual(polling_status(self.store.root)['collection']['used_bytes'],collection_usage(self.store.root)['used_bytes'])
        self.assertEqual(before,self.inventory())

    def test_corrupt_status_is_not_overwritten_and_doctor_reports_it(self):
        self.poll(); path=self.store.root/STATE_NAME
        bad=read_poll_state(self.store.root); bad['feeds']['nber_ap']['total_failures']=-1
        path.write_text(json.dumps(bad)); before=self.inventory()
        with self.assertRaises(ValueError): self.poll()
        self.assertEqual(before,self.inventory())
        self.assertIn('research_collection_status_invalid',{i['issue'] for i in inspect_store(self.store.root)['issues']})

    def test_worker_import_and_metadata_fingerprint_do_not_import_numpy_or_pandas(self):
        code="import sys; import digalpha.poll_worker; from digalpha.research_polling import poll_sources; from digalpha.integrity import implementation_digest; implementation_digest(); assert 'numpy' not in sys.modules and 'pandas' not in sys.modules"
        result=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)

    @unittest.skipUnless(os.name=='nt','Windows schedule plan')
    def test_windows_schedule_plan_is_hidden_unprivileged_30_minutes_without_registration(self):
        script=Path(__file__).resolve().parents[1]/'tools'/'research_schedule.ps1'
        result=subprocess.run([shutil.which('pwsh') or 'powershell.exe','-NoProfile','-File',str(script),'-Mode','Plan',
                               '-Python',sys.executable,'-Store',str(self.root/'space & name')],
                              capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)
        plan=json.loads(result.stdout); self.assertEqual(plan['mutations'],0)
        root=ET.fromstring(plan['xml']); ns={'t':'http://schemas.microsoft.com/windows/2004/02/mit/task'}
        def value(path): return root.find(path,ns).text
        self.assertEqual(value('t:Triggers/t:TimeTrigger/t:Repetition/t:Interval'),'PT30M')
        self.assertEqual(value('t:Settings/t:MultipleInstancesPolicy'),'IgnoreNew')
        self.assertEqual(value('t:Settings/t:Hidden'),'true'); self.assertEqual(value('t:Settings/t:WakeToRun'),'false')
        self.assertEqual(value('t:Principals/t:Principal/t:RunLevel'),'LeastPrivilege')
        self.assertEqual(value('t:Principals/t:Principal/t:LogonType'),'InteractiveToken')
        self.assertTrue(value('t:Actions/t:Exec/t:Command').endswith('pythonw.exe'))
        self.assertIn('-B -m digalpha.poll_worker --store "',value('t:Actions/t:Exec/t:Arguments'))
        self.assertIn('space & name',value('t:Actions/t:Exec/t:Arguments'))
        self.assertFalse((self.root/'space & name').exists())


if __name__=='__main__': unittest.main()
