"""Actual process termination at publication/commit boundaries, not exception mocks."""
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from digalpha.doctor import inspect_store
from digalpha.library import build_library
from digalpha.library_benchmark import library_digest
from digalpha.library_cache import build_library_cached
from digalpha.report import render_report, save_report
from digalpha.storage import BoundedStore
from digalpha import workflows as w

CARDS = {'sources': [], 'factors': []}
CONFIG = '''schema_version=1
name="crash boundary fixture"
[[steps]]
id="study"
operation="synthetic_seasonality"
[steps.parameters]
bootstrap_repeats=99
'''
RECORD = {'kind': 'stock_factor_research', 'data_kind': 'synthetic', 'split_date': '2020-01-01',
          'provenance': 'SYNTHETIC_ONLY crash fixture; no market evidence', 'config': {},
          'date_start': '2019-01-01', 'date_end': '2020-12-31', 'symbols': 2,
          'factors': {'candidate': {'train': {'metrics': {'periods': 20, 'rank_ic_mean': .1}},
                     'holdout': {'metrics': {'periods': 10, 'sharpe_zero_rf': .2, 'rank_ic_mean': .1,
                       'total_return': .01, 'mean_turnover': .2, 'mean_signal_size_rank_corr': 0.,
                       'active_periods': 10}, 'periods': []}, 'flags': []}}}

CHILD = r'''
import json,os,sys,time
from pathlib import Path
from digalpha.storage import BoundedStore
from digalpha.report import save_report
from digalpha import workflows as w
root, config, phase, payload = sys.argv[1:]
s=BoundedStore(Path(root)); record=json.loads(payload)
def checkpoint():
    print('checkpoint',flush=True)
    time.sleep(120)
    raise AssertionError('Parent failed to terminate the child at checkpoint')
if phase.startswith('lock_'):
    with s.lock('.'+phase[5:]+'.lock'):
        checkpoint()
elif phase in ('staged','partial_publish'):
    if phase=='staged':
        original=os.fsync
        def fsync(fd):
            original(fd)
            checkpoint()
        os.fsync=fsync
    else:
        original=Path.replace
        def replace(path,target):
            result=original(path,target)
            checkpoint()
            return result
        Path.replace=replace
    save_report(s,record)
else:
    def execute(store,step,context,input_filename):
        # Intentionally omit workflow fields. The publisher must bind them.
        return save_report(store,record)
    w._execute_step=execute
    original=w._append
    def append(store,job,events,previous,event,payload):
        if phase=='before_commit' and event=='step_succeeded': checkpoint()
        result=original(store,job,events,previous,event,payload)
        if ((phase=='after_commit' and event=='step_succeeded')
                or (phase=='after_completed' and event=='completed')): checkpoint()
        return result
    w._append=append
    w.run_workflow(s,Path(config))
'''


class CrashRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name); self.store = BoundedStore(self.root/'store')
        self.config = self.root/'job.toml'; self.config.write_text(CONFIG, encoding='utf-8')

    def snapshot(self):
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.store.root.iterdir() if p.is_file()}

    def kill_at(self, phase, while_alive=None):
        flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        proc = subprocess.Popen([sys.executable, '-B', '-c', CHILD, str(self.store.root), str(self.config),
                                 phase, json.dumps(RECORD)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, creationflags=flags)
        received = queue.Queue()
        reader = threading.Thread(target=lambda: received.put(proc.stdout.readline()), daemon=True)
        reader.start()
        try:
            line = received.get(timeout=20).strip()
            if line != 'checkpoint':
                _, errors = proc.communicate(timeout=10)
                self.fail('Child did not reach checkpoint: '+errors)
            reader.join(timeout=1)
            if while_alive:
                while_alive()
        finally:
            if proc.poll() is None:
                proc.kill()
            _, errors = proc.communicate(timeout=10)
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(errors, '')

    def library(self):
        direct = build_library(self.store, CARDS)
        cached = build_library_cached(self.store, CARDS)
        self.assertEqual(library_digest(direct), library_digest(cached))
        return direct

    def test_write_and_experiment_locks_exclude_concurrent_owner_and_release_on_kill(self):
        for name in ('write', 'experiment'):
            with self.subTest(name=name):
                def competing():
                    with self.assertRaisesRegex(RuntimeError, 'another process'):
                        with self.store.lock('.'+name+'.lock'):
                            self.fail('Two owners acquired the same lock')
                self.kill_at('lock_'+name, competing)
                with self.store.lock('.'+name+'.lock'):
                    self.assertEqual((self.store.root/('.'+name+'.lease')).stat().st_size, 0)
        self.store.write_bundle({'after-kill.json': '{}'})

    def test_death_during_staging_preserves_pending_bytes_and_allows_next_writer(self):
        self.kill_at('staged')
        pending = {p.name: p.read_bytes() for p in self.store.root.glob('.pending-*')}
        self.assertTrue(pending)
        self.assertFalse(list(self.store.root.glob('run-*')))
        self.store.write_bundle({'after-kill.json': '{}'})
        self.assertEqual(pending, {p.name: p.read_bytes() for p in self.store.root.glob('.pending-*')})
        self.assertIn('uncommitted_temporary_artifact', {i['issue'] for i in inspect_store(self.store.root)['issues']})

    def test_death_during_publication_quarantines_partial_report_without_deleting_it(self):
        self.kill_at('partial_publish')
        original = self.snapshot()
        result = self.library()
        self.assertEqual(result['evidence_count'], 0)
        self.assertEqual(result['quarantined_reports'][0]['reason'], 'missing_or_invalid_report_pair')
        self.assertIn('暂未纳入证据', render_report(result))
        for name, digest in original.items():
            self.assertEqual(self.snapshot()[name], digest)
        self.store.write_bundle({'after-kill.json': '{}'})

    def test_kill_before_commit_retries_and_never_admits_old_uncommitted_output(self):
        self.kill_at('before_commit')
        job = json.loads(next(self.store.root.glob('workflow-*-0000.json')).read_text())['job_id']
        self.assertEqual(w.workflow_status(self.store, job)['status'], 'incomplete')
        result = self.library()
        self.assertEqual(result['evidence_count'], 0)
        self.assertEqual(len(result['quarantined_reports']), 1)
        original = {p.name: p.read_bytes() for p in self.store.root.glob('run-*')}
        with patch.object(w, '_execute_step', side_effect=lambda store,*args: save_report(store, RECORD)):
            resumed = w.run_workflow(self.store, self.config, resume=job)
        self.assertEqual(resumed['attempts'], {'study': 2})
        result = self.library()
        self.assertEqual(result['evidence_count'], 2)
        self.assertEqual(len(result['quarantined_reports']), 1)
        self.assertEqual(result['evidence_admission']['committed_reports_checked'], 1)
        for name, payload in original.items():
            self.assertEqual((self.store.root/name).read_bytes(), payload)
        before = self.snapshot()
        with patch.object(w, '_execute_step', side_effect=AssertionError('Must reuse')):
            again = w.run_workflow(self.store, self.config, resume=job)
        self.assertEqual(again['reused_completed_steps'], 1)
        self.assertEqual(self.snapshot(), before)

    def test_kill_after_commit_or_completion_reuses_output_without_recalculation(self):
        for phase in ('after_commit', 'after_completed'):
            with self.subTest(phase=phase):
                # Separate stores retain each scenario's complete evidence.
                self.store = BoundedStore(self.root/phase)
                self.kill_at(phase)
                job = json.loads(next(self.store.root.glob('workflow-*-0000.json')).read_text())['job_id']
                self.assertEqual(self.library()['evidence_count'], 2)
                before = self.snapshot()
                with patch.object(w, '_execute_step', side_effect=AssertionError('Must not run')):
                    resumed = w.run_workflow(self.store, self.config, resume=job)
                self.assertEqual(resumed['status'], 'completed')
                self.assertEqual(resumed['reused_completed_steps'], 1)
                for name, digest in before.items():
                    self.assertEqual(self.snapshot()[name], digest)
                if phase == 'after_completed':
                    self.assertEqual(self.snapshot(), before)
                self.assertEqual(len(list(self.store.root.glob('run-*.json'))), 1)

    def test_legacy_sentinel_is_never_automatically_broken(self):
        for name in ('.write.lock', '.experiment.lock'):
            path = self.store.root/name; path.write_text('legacy owner unknown')
            before = self.snapshot()
            with self.assertRaisesRegex(RuntimeError, 'operator inspection'):
                with self.store.lock(name):
                    self.fail('Legacy sentinel must block')
            self.assertEqual(self.snapshot(), before)

    def test_committed_output_tamper_fails_even_with_a_warm_projection_cache(self):
        with patch.object(w, '_execute_step', side_effect=lambda store,*args: save_report(store, RECORD)):
            job = w.run_workflow(self.store, self.config)
        self.library()
        path = self.store.root/job['outputs']['study'][1]['file']
        path.write_bytes(path.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError, 'changed'):
            build_library_cached(self.store, CARDS)
        self.assertIn('workflow_receipt_invalid', {i['issue'] for i in inspect_store(self.store.root)['issues']})

    def test_missing_workflow_context_cannot_turn_a_new_output_into_a_legacy_report(self):
        self.kill_at('before_commit')
        path = next(self.store.root.glob('run-*.json'))
        record = json.loads(path.read_text()); del record['workflow_context']
        path.write_text(json.dumps(record))
        result = self.library()
        self.assertEqual(result['evidence_count'], 0)
        self.assertEqual(result['quarantined_reports'][0]['reason'], 'workflow_output_not_committed')

    def test_publisher_rejects_wrong_attempt_and_does_not_leak_context_to_standalone_calls(self):
        def wrong(store,*args):
            return save_report(store, {**RECORD, 'workflow_context': {'job_id': 'wrong'}})
        with patch.object(w, '_execute_step', side_effect=wrong), self.assertRaisesRegex(RuntimeError, 'provenance'):
            w.run_workflow(self.store, self.config)
        self.assertFalse(list(self.store.root.glob('run-*.json')))
        path = Path(save_report(self.store, RECORD)['json'])
        record = json.loads(path.read_text())
        self.assertNotIn('workflow_context', record)
        self.assertEqual(record['artifact_publication']['mode'], 'standalone')


if __name__ == '__main__':
    unittest.main()
