import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from digalpha.library import build_library
from digalpha.report import save_report
from digalpha.storage import BoundedStore
from digalpha.workflows import run_workflow,workflow_status
from digalpha.workflow_control import request_cancellation,list_workflows
from test_crash_recovery import CONFIG,RECORD,CARDS


class WorkflowControlTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name); self.store=BoundedStore(self.root/'store')
        self.config=self.root/'job.toml'; self.config.write_text(CONFIG)

    def job_id(self):
        return json.loads(next(self.store.root.glob('workflow-*-0000.json')).read_text())['job_id']

    def test_request_during_compute_quarantines_output_and_is_terminal(self):
        def execute(store,step,context,source):
            paths=save_report(store,RECORD)
            request=request_cancellation(store,context['job_id'],'stop after current calculation')
            self.assertEqual(request['status'],'cancellation_requested')
            self.assertEqual(workflow_status(store,context['job_id'])['status'],'running')
            return paths
        with patch('digalpha.workflows._execute_step',side_effect=execute),self.assertRaisesRegex(RuntimeError,'cancelled'):
            run_workflow(self.store,self.config)
        job=self.job_id(); status=workflow_status(self.store,job)
        self.assertEqual(status['status'],'cancelled'); self.assertEqual(status['completed_steps'],[])
        result=build_library(self.store,CARDS)
        self.assertEqual(result['evidence_count'],0); self.assertEqual(len(result['quarantined_reports']),1)
        source=result['quarantined_reports'][0]['file']
        other=self.root/'other.toml'
        other.write_text('schema_version=1\nname="cannot adopt cancelled output"\n[[steps]]\nid="verify"\noperation="verify_study"\ninput_file="'+source+'"\n')
        with self.assertRaisesRegex(ValueError,'not admitted'):
            run_workflow(self.store,other)
        before={p.name:p.read_bytes() for p in self.store.root.iterdir()}
        self.assertEqual(request_cancellation(self.store,job)['status'],'request_already_recorded')
        with self.assertRaisesRegex(ValueError,'terminal'):
            run_workflow(self.store,self.config,resume=job)
        self.assertEqual(before,{p.name:p.read_bytes() for p in self.store.root.iterdir()})
        self.assertEqual(list_workflows(self.store)['jobs'][0]['status'],'cancelled')

    def test_cancellation_before_retry_does_not_execute_failed_step(self):
        with patch('digalpha.workflows._execute_step',side_effect=RuntimeError('fixture failure')),self.assertRaises(RuntimeError):
            run_workflow(self.store,self.config)
        job=self.job_id(); request_cancellation(self.store,job)
        with patch('digalpha.workflows._execute_step',side_effect=AssertionError('must not compute')),self.assertRaisesRegex(RuntimeError,'cancelled'):
            run_workflow(self.store,self.config,resume=job)
        self.assertEqual(workflow_status(self.store,job)['attempts'],{'study':1})

    def test_completed_job_rejects_new_request_and_listing_is_readonly(self):
        with patch('digalpha.workflows._execute_step',side_effect=lambda store,*args:save_report(store,RECORD)):
            job=run_workflow(self.store,self.config)['job_id']
        before={p.name:p.read_bytes() for p in self.store.root.iterdir()}
        with self.assertRaisesRegex(ValueError,'terminal'): request_cancellation(self.store,job)
        self.assertEqual(list_workflows(self.store)['count'],1)
        self.assertEqual(before,{p.name:p.read_bytes() for p in self.store.root.iterdir()})

    def test_loaded_process_refuses_new_jobs_after_source_fingerprint_changes(self):
        from digalpha import workflows as w
        with patch.object(w,'implementation_digest',return_value='f'*64):
            with self.assertRaisesRegex(ValueError,'changed since this process loaded'):
                run_workflow(self.store,self.config)
        self.assertEqual(list(self.store.root.iterdir()),[])


if __name__=='__main__': unittest.main()
