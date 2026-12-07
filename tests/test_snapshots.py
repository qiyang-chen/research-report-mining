import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from digalpha.doctor import inspect_store
from digalpha.library import build_library
from digalpha.library_benchmark import library_digest
from digalpha.report import save_report
from digalpha.snapshots import export_snapshot,inspect_snapshot,restore_snapshot,EXCLUDED
from digalpha.storage import BoundedStore
from digalpha.workflows import run_workflow,workflow_status,_lease
from test_crash_recovery import CONFIG,RECORD,CARDS


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name); self.store=BoundedStore(self.root/'source'); self.archive=self.root/'backup.zip'
        self.config=self.root/'job.toml'; self.config.write_text(CONFIG)

    def job(self):
        with patch('digalpha.workflows._execute_step',side_effect=lambda store,*args:save_report(store,RECORD)):
            return run_workflow(self.store,self.config)

    def inventory(self,root):
        return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.name not in EXCLUDED}

    def test_complete_roundtrip_preserves_receipts_library_and_resume_without_duplication(self):
        job=self.job(); before=self.inventory(self.store.root)
        self.store.replace_derived('library.html','derived only')
        exported=export_snapshot(self.store,self.archive)
        self.assertEqual(exported['source_files_deleted'],0)
        self.assertEqual(before,self.inventory(self.store.root))
        restored=restore_snapshot(self.archive,self.root/'restored')
        target=BoundedStore(Path(restored['destination']))
        self.assertEqual(before,self.inventory(target.root))
        self.assertFalse((target.root/'library.html').exists())
        self.assertEqual(inspect_store(target.root)['status'],'healthy')
        self.assertEqual(library_digest(build_library(self.store,CARDS)),library_digest(build_library(target,CARDS)))
        baseline=self.inventory(target.root)
        with patch('digalpha.workflows._execute_step',side_effect=AssertionError('no repeated work')):
            result=run_workflow(target,self.config,resume=job['job_id'])
        self.assertEqual(result['reused_completed_steps'],1)
        self.assertEqual(baseline,self.inventory(target.root))

    def test_export_refuses_active_job_and_never_overwrites_destination(self):
        job=self.job()
        with _lease(self.store,job['job_id'],create=False),self.assertRaisesRegex(RuntimeError,'another process'):
            export_snapshot(self.store,self.archive)
        self.assertFalse(self.archive.exists())
        self.archive.write_bytes(b'existing user bytes')
        with self.assertRaisesRegex(ValueError,'already exist'): export_snapshot(self.store,self.archive)
        self.assertEqual(self.archive.read_bytes(),b'existing user bytes')
        with self.assertRaisesRegex(ValueError,'outside'): export_snapshot(self.store,self.store.root/'backup.zip')

    def test_incomplete_report_and_pending_payload_are_preserved_not_silently_pruned(self):
        paths=save_report(self.store,RECORD); Path(paths['html']).unlink()
        pending=self.store.root/('.pending-'+'a'*32); pending.write_bytes(b'partial calculation')
        before=self.inventory(self.store.root)
        exported=export_snapshot(self.store,self.archive)
        self.assertGreater(exported['review_issue_count'],0)
        result=restore_snapshot(self.archive,self.root/'restore')
        self.assertEqual(result['health']['status'],'needs_attention')
        self.assertEqual(before,self.inventory(Path(result['destination'])))
        self.assertEqual(build_library(BoundedStore(Path(result['destination'])),CARDS)['evidence_count'],0)

    def members(self):
        with zipfile.ZipFile(self.archive) as z:
            return {i.filename:z.read(i) for i in z.infolist()}

    def write_members(self,members):
        with zipfile.ZipFile(self.archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for name,value in members.items(): z.writestr(name,value)

    def test_corrupt_content_duplicate_traversal_and_symlink_members_are_rejected(self):
        self.job(); export_snapshot(self.store,self.archive); original=self.members()
        name=next(n for n in original if n.startswith('run-') and n.endswith('.json'))
        bad=dict(original); bad[name]+=b' '; self.write_members(bad)
        with self.assertRaises(ValueError): inspect_snapshot(self.archive)
        bad=dict(original); bad['../outside.json']=b'{}'; self.write_members(bad)
        with self.assertRaises(ValueError): restore_snapshot(self.archive,self.root/'restore')
        self.assertFalse((self.root/'restore').exists()); self.assertFalse((self.root/'outside.json').exists())
        self.write_members(original)
        with zipfile.ZipFile(self.archive,'a') as z:
            info=zipfile.ZipInfo('run-link.json'); info.create_system=3; info.external_attr=0o120777<<16
            z.writestr(info,'outside')
        with self.assertRaises(ValueError): inspect_snapshot(self.archive)
        self.write_members(original)
        with zipfile.ZipFile(self.archive,'a') as z:
            z.writestr(name.upper(),original[name])
        with self.assertRaisesRegex(ValueError,'Duplicate'): inspect_snapshot(self.archive)

    def test_failed_restore_leaves_existing_target_untouched_and_cleans_owned_staging(self):
        self.job(); export_snapshot(self.store,self.archive)
        target=self.root/'restore'; target.mkdir(); sentinel=target/'user.txt'; sentinel.write_text('preserve')
        with self.assertRaises(ValueError): restore_snapshot(self.archive,target)
        self.assertEqual(sentinel.read_text(),'preserve')
        target=self.root/'new-target'
        with patch('digalpha.snapshots._check_health',side_effect=ValueError('controlled validation failure')):
            with self.assertRaises(ValueError): restore_snapshot(self.archive,target)
        self.assertFalse(target.exists()); self.assertEqual(list(self.root.glob('.restore-*')),[])

    def test_expanded_size_and_inventory_digest_cannot_be_forged(self):
        self.job(); export_snapshot(self.store,self.archive); original=self.members()
        manifest=json.loads(original['manifest.json'])
        for change in (lambda m:m.update(expanded_bytes=33*1024**2),
                       lambda m:m['entries'][0].update(bytes=2*1024**2+1),
                       lambda m:m.update(entries_sha256='a'*64)):
            bad=copy.deepcopy(manifest); change(bad); members=dict(original)
            members['manifest.json']=json.dumps(bad).encode(); self.write_members(members)
            with self.assertRaises(ValueError): inspect_snapshot(self.archive)


if __name__=='__main__': unittest.main()
