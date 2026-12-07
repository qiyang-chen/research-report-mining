from contextlib import ExitStack
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from digalpha.report import save_report
from digalpha.storage import BoundedStore
from digalpha import workflows as w

SYNTHETIC = '''schema_version=1
name="synthetic test"
allow_network=false
[[steps]]
id="study"
operation="synthetic_seasonality"
[steps.parameters]
seed=781
bootstrap_repeats=99
[[steps]]
id="verify"
operation="verify_study"
input_step="study"
'''


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name); self.store=BoundedStore(self.root/'store')
        self.config=self.root/'workflow.toml'; self.config.write_text(SYNTHETIC,encoding='utf-8')
        # Other engineering agents may edit source concurrently; tests bind a
        # controlled identity, and separately verify changed identities fail.
        self.stack=ExitStack(); self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(w,'implementation_digest',return_value='c'*64))
        self.stack.enter_context(patch.object(w,'_LOADED_IMPLEMENTATION','c'*64))
        self.stack.enter_context(patch.object(w,'_catalog_hash',return_value='d'*64))

    def job_id(self):
        plans=list(self.store.root.glob('workflow-*-0000.json'))
        self.assertEqual(len(plans),1)
        return json.loads(plans[0].read_text(encoding='utf-8'))['job_id']

    @staticmethod
    def fake(store,step,context,input_filename):
        return save_report(store,{'kind':'workflow_test_artifact','step':step['id'],'workflow_context':context,
                                  'implementation_sha256':context['implementation_sha256']})

    def test_strict_config_rejects_unknown_fields_forward_references_and_coercion(self):
        good=w.validate_workflow(self.config)
        self.assertFalse(good['allow_network']); self.assertEqual(good['steps'][0]['parameters']['seed'],781)
        bad_text=[SYNTHETIC+'\nextra=1\n', SYNTHETIC.replace('schema_version=1','schema_version=true'),
            SYNTHETIC.replace('allow_network=false','allow_network="false"'),
            SYNTHETIC.replace('seed=781','seed=true'), SYNTHETIC.replace('seed=781','seed=-1'),
            SYNTHETIC.replace('bootstrap_repeats=99','bootstrap_repeats=9'),
            SYNTHETIC.replace('id="verify"','id="study"'), SYNTHETIC.replace('input_step="study"','input_step="verify"'),
            SYNTHETIC.replace('operation="synthetic_seasonality"','operation="shell"'),
            SYNTHETIC.replace('input_step="study"','input_file="../report.json"'),
            SYNTHETIC.replace('input_step="study"','input_step="study"\ninput_file="run-20261207T000000Z-12345678.json"'),
            SYNTHETIC.replace('operation="synthetic_seasonality"','operation="seasonality_study"').replace('seed=781\n',''),
            SYNTHETIC.replace('name="synthetic test"','name="a"\nname="b"')]
        for content in bad_text:
            self.config.write_text(content,encoding='utf-8')
            with self.subTest(content=content[:60]),self.assertRaises(ValueError):
                w.validate_workflow(self.config)
        self.config.write_text('#'*(w.MAX_CONFIG+1),encoding='utf-8')
        with self.assertRaises(ValueError): w.validate_workflow(self.config)
        self.assertFalse(list(self.store.root.iterdir()))

    def test_real_synthetic_workflow_full_replay_and_idempotent_resume(self):
        with patch('digalpha.network.build_opener',side_effect=AssertionError('No network')):
            result=w.run_workflow(self.store,self.config)
            self.assertEqual(result['status'],'completed')
            self.assertEqual(result['completed_steps'],['study','verify'])
            records={k:json.loads((self.store.root/v[0]['file']).read_text(encoding='utf-8')) for k,v in result['outputs'].items()}
            self.assertEqual(records['study']['data_kind'],'synthetic')
            self.assertEqual(records['study']['coverage_audit']['status'],'passed')
            self.assertEqual(records['verify']['paired_intervals_verified'],40)
            self.assertEqual(records['verify']['monthly_book_rows_verified'],5400)
            before={p.name:p.read_bytes() for p in self.store.root.iterdir() if p.is_file()}
            with patch.object(w,'_execute_step',side_effect=AssertionError('No duplicated work')):
                again=w.run_workflow(self.store,self.config,resume=result['job_id'])
            self.assertEqual(again['reused_completed_steps'],2)
            self.assertEqual(before,{p.name:p.read_bytes() for p in self.store.root.iterdir() if p.is_file()})
            self.assertFalse((self.store.root/'llm_usage.json').exists())

    def test_failed_step_retries_but_committed_step_is_not_recomputed(self):
        calls=[]
        def failing(store,step,context,input_filename):
            calls.append(step['id'])
            paths=self.fake(store,step,context,input_filename)
            if step['id']=='verify': raise RuntimeError('failure after artifact publication')
            return paths
        with patch.object(w,'_execute_step',side_effect=failing):
            with self.assertRaisesRegex(RuntimeError,'Workflow [0-9a-f]{16} failed'):
                w.run_workflow(self.store,self.config)
        job=self.job_id(); status=w.workflow_status(self.store,job)
        self.assertEqual(status['status'],'failed'); self.assertEqual(status['completed_steps'],['study'])
        prior_runs={p.name:p.read_bytes() for p in self.store.root.glob('run-*')}
        def recovered(store,step,context,input_filename):
            calls.append(step['id']); self.assertEqual(step['id'],'verify')
            return self.fake(store,step,context,input_filename)
        with patch.object(w,'_execute_step',side_effect=recovered):
            result=w.run_workflow(self.store,self.config,resume=job)
        self.assertEqual(result['status'],'completed'); self.assertEqual(result['reused_completed_steps'],1)
        self.assertEqual(result['attempts'],{'study':1,'verify':2})
        self.assertEqual(calls,['study','verify','verify'])
        for name,data in prior_runs.items(): self.assertEqual((self.store.root/name).read_bytes(),data)

    def test_hash_code_config_and_transitive_input_changes_prevent_reuse(self):
        original=save_report(self.store,{'kind':'workflow_test_artifact'})
        source_ref=w._reference(self.store,Path(original['json']).name)
        linked=save_report(self.store,{'kind':'workflow_test_artifact','source_reference':source_ref})
        self.config.write_text('schema_version=1\nname="external"\n[[steps]]\nid="check"\noperation="verify_study"\ninput_file="'+Path(linked['json']).name+'"\n',encoding='utf-8')
        with patch.object(w,'_execute_step',side_effect=self.fake): result=w.run_workflow(self.store,self.config)
        job=result['job_id']
        with patch.object(w,'implementation_digest',return_value='e'*64):
            with self.assertRaisesRegex(ValueError,'changed'): w.run_workflow(self.store,self.config,resume=job)
        self.config.write_text(self.config.read_text().replace('name="external"','name="changed"'))
        with self.assertRaisesRegex(ValueError,'changed'): w.run_workflow(self.store,self.config,resume=job)
        self.config.write_text(self.config.read_text().replace('name="changed"','name="external"'))
        output=self.store.root/result['outputs']['check'][1]['file']; saved=output.read_bytes(); output.write_bytes(saved+b' ')
        with self.assertRaisesRegex(ValueError,'changed'): w.run_workflow(self.store,self.config,resume=job)
        output.write_bytes(saved)
        source=Path(original['json']); source.write_bytes(source.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'changed'): w.run_workflow(self.store,self.config,resume=job)

    def test_failed_job_with_an_active_resume_lease_is_running(self):
        with patch.object(w, '_execute_step', side_effect=RuntimeError('controlled failure')):
            with self.assertRaises(RuntimeError):
                w.run_workflow(self.store, self.config)
        job = self.job_id()
        self.assertEqual(w.workflow_status(self.store, job)['status'], 'failed')
        with w._lease(self.store, job, create=False):
            status = w.workflow_status(self.store, job)
            self.assertEqual(status['status'], 'running')
            self.assertEqual(status['last_event'], 'failed')
        self.assertEqual(w.workflow_status(self.store, job)['status'], 'failed')

    def test_default_policy_blocks_network_before_socket_creation(self):
        def network_attempt(*args):
            from digalpha.network import request_bytes
            request_bytes('https://example.com')
        with patch.object(w,'_execute_step',side_effect=network_attempt), patch('digalpha.network.build_opener',side_effect=AssertionError('Socket path reached')):
            with self.assertRaises(RuntimeError): w.run_workflow(self.store,self.config)
        self.assertEqual(w.workflow_status(self.store,self.job_id())['status'],'failed')

    def test_event_chain_tampering_and_uncommitted_crash_state(self):
        with patch.object(w,'_execute_step',side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt): w.run_workflow(self.store,self.config)
        job=self.job_id(); self.assertEqual(w.workflow_status(self.store,job)['status'],'interrupted')
        # Remove only the terminal event in this temporary fixture to model abrupt death.
        paths=sorted(self.store.root.glob('workflow-*.json')); paths[-1].unlink()
        status=w.workflow_status(self.store,job)
        self.assertEqual(status['status'],'incomplete'); self.assertFalse(status['completed_steps'])
        with patch.object(w,'_execute_step',side_effect=self.fake):
            result=w.run_workflow(self.store,self.config,resume=job)
        self.assertEqual(result['attempts']['study'],2)
        paths=sorted(self.store.root.glob('workflow-*.json')); paths[1].write_bytes(paths[1].read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'hash chain'): w.workflow_status(self.store,job)

    def test_sixteen_research_steps_deduplicate_contracts_in_bounded_plan(self):
        content='schema_version=1\nname="bounded sixteen"\n'
        for i in range(16):
            content+='[[steps]]\nid="step_'+str(i)+'"\noperation="synthetic_seasonality"\n'
        self.config.write_text(content,encoding='utf-8')
        with patch.object(w,'_execute_step',side_effect=self.fake): result=w.run_workflow(self.store,self.config)
        self.assertEqual(len(result['completed_steps']),16)
        plan=next(self.store.root.glob('workflow-*-0000.json'))
        contracts=json.loads(plan.read_text(encoding='utf-8'))['payload']['research_contracts']
        self.assertEqual(len(contracts['by_step']),16)
        self.assertEqual(len(contracts['definitions']),1)
        self.assertLess(plan.stat().st_size,w.MAX_EVENT)

    def test_kernel_lease_prevents_concurrent_runs_and_releases_after_process_exit(self):
        job='a'*16
        code="from pathlib import Path\nimport time\nfrom digalpha.storage import BoundedStore\nfrom digalpha.workflows import _lease\ns=BoundedStore(Path(__import__('sys').argv[1]))\nwith _lease(s,'"+job+"'):\n print('locked',flush=True)\n time.sleep(30)\n"
        flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
        process=subprocess.Popen([sys.executable,'-B','-c',code,str(self.store.root)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,creationflags=flags)
        try:
            self.assertEqual(process.stdout.readline().strip(),'locked')
            with self.assertRaisesRegex(RuntimeError,'another process'):
                with w._lease(self.store,job): pass
        finally:
            if process.poll() is None: process.terminate()
            process.communicate(timeout=10)
        with w._lease(self.store,job,create=False): pass
        self.assertEqual((self.store.root/('workflow-'+job+'.lease')).stat().st_size,1)

    def test_budget_keeps_history_and_completed_resume_needs_no_write_headroom(self):
        small=BoundedStore(self.root/'small',max_bytes=1024)
        small.write_bundle({'history.json':'{}'})
        with self.assertRaisesRegex(ValueError,'headroom'): w.run_workflow(small,self.config)
        self.assertEqual((small.root/'history.json').read_text(),'{}')
        self.assertEqual({p.name for p in small.root.iterdir()},{'history.json','.write.lease'})
        with patch.object(w,'_execute_step',side_effect=self.fake): result=w.run_workflow(self.store,self.config)
        tight=BoundedStore(self.store.root,max_bytes=self.store.usage_bytes())
        again=w.run_workflow(tight,self.config,resume=result['job_id'])
        self.assertEqual(again['status'],'completed')


if __name__=='__main__':
    unittest.main()
