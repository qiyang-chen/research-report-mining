import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from digalpha.doctor import inspect_store
from digalpha.library import build_library
from digalpha.library_benchmark import library_digest
from digalpha.library_cache import build_library_cached
from digalpha.report import save_report
from digalpha.storage import BoundedStore
from digalpha import workflows as w
from test_crash_recovery import CARDS, CONFIG, RECORD


class EvidenceAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name); self.store = BoundedStore(self.root/'store')
        self.config = self.root/'config.toml'; self.config.write_text(CONFIG)

    def job(self):
        with patch.object(w, '_execute_step', side_effect=lambda store,*args: save_report(store, RECORD)):
            return w.run_workflow(self.store, self.config)

    def both(self):
        direct = build_library(self.store, CARDS)
        cached = build_library_cached(self.store, CARDS)
        self.assertEqual(library_digest(direct), library_digest(cached))
        return cached

    def test_pair_absence_and_restoration_change_admission_without_redecoding_json(self):
        paths = save_report(self.store, RECORD)
        page = Path(paths['html']); original = page.read_bytes()
        result = self.both()
        self.assertEqual(result['evidence_count'], 2)
        self.assertEqual(next(iter(result['runs'].values()))['admission'], 'standalone_pair_without_workflow_receipt')
        page.unlink()  # Temporary fixture only: simulate partial loss of publication.
        result = self.both()
        self.assertEqual(result['evidence_count'], 0)
        self.assertEqual(result['cache_stats']['source_reports_parsed'], 0)
        page.write_bytes(original)
        self.assertEqual(self.both()['evidence_count'], 2)
        report = Path(paths['json']); record = json.loads(report.read_text())
        del record['artifact_publication']; report.write_text(json.dumps(record))
        result = self.both()
        self.assertEqual(next(iter(result['runs'].values()))['admission'], 'legacy_pair_without_workflow_receipt')

    def test_receipt_loss_quarantines_a_cache_hit_and_receipt_restoration_recovers_it(self):
        job = self.job(); self.both()
        paths = sorted(self.store.root.glob('workflow-*.json'))
        saved = {p:p.read_bytes() for p in paths[-2:]}
        for p in saved: p.unlink()  # Model lost tail in a temporary store.
        result = self.both()
        self.assertEqual(result['evidence_count'], 0)
        self.assertEqual(result['cache_stats']['source_reports_parsed'], 0)
        self.assertEqual(result['quarantined_reports'][0]['reason'], 'workflow_output_not_committed')
        for p, data in saved.items(): p.write_bytes(data)
        result = self.both()
        self.assertEqual(result['evidence_count'], 2)
        self.assertEqual(result['cache_stats']['source_reports_parsed'], 0)
        self.assertEqual(result['runs'][Path(job['outputs']['study'][0]['file']).stem]['admission'], 'workflow_commit_verified')

    def test_invalid_publication_metadata_is_not_treated_as_legacy(self):
        path = Path(save_report(self.store, RECORD)['json'])
        original = json.loads(path.read_text())
        for value in (None, {}, {'schema_version':True,'mode':'standalone'}, {'schema_version':1,'mode':'unknown'}, []):
            with self.subTest(value=value):
                record = {**original, 'artifact_publication':value}; path.write_text(json.dumps(record))
                result = self.both()
                self.assertEqual(result['evidence_count'], 0)
                self.assertEqual(result['quarantined_reports'][0]['reason'], 'invalid_publication_metadata')

    def test_broken_workflow_history_fails_closed_instead_of_silently_dropping_its_evidence(self):
        self.job(); self.both()
        event = sorted(self.store.root.glob('workflow-*.json'))[1]
        event.write_bytes(event.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError, 'hash chain'):
            build_library_cached(self.store, CARDS)
        health = inspect_store(self.store.root)
        self.assertEqual(health['status'], 'needs_attention')
        self.assertIn('workflow_receipt_invalid', {i['issue'] for i in health['issues']})

    def rewrite(self, events):
        previous = None
        for event in events:
            event['previous_sha256'] = previous
            payload = w._dump(event).encode()
            path = self.store.root/f"workflow-{event['job_id']}-{event['sequence']:04d}.json"
            path.write_bytes(payload)
            previous = hashlib.sha256(payload).hexdigest()

    def test_semantically_invalid_receipts_are_rejected_even_when_hash_chain_is_consistent(self):
        job = self.job(); original, _ = w._events(self.store, job['job_id'])
        mutations = [
            lambda e: e[0]['payload'].update(runtime=[]),
            lambda e: e[0]['payload'].update(external_inputs={'unexpected':[]}),
            lambda e: e[0]['payload']['research_contracts']['definitions'].clear(),
            lambda e: e[2]['payload'].update(duration_seconds=-1),
            lambda e: e[2]['payload'].update(attempt=True),
            lambda e: e[1].update(event={}),
            lambda e: e[1].update(created_utc='not a UTC timestamp'),
        ]
        for mutate in mutations:
            events = copy.deepcopy(original); mutate(events); self.rewrite(events)
            with self.assertRaises(ValueError):
                w.workflow_status(self.store, job['job_id'])
            with self.assertRaises(ValueError):
                build_library_cached(self.store, CARDS)
        self.rewrite(original)
        self.assertEqual(self.both()['evidence_count'], 2)

    def test_transitive_input_mutation_prevents_cached_output_admission(self):
        leaf = save_report(self.store, {'kind':'reference_fixture'})
        ref = w._reference(self.store, Path(leaf['json']).name)
        source = save_report(self.store, {'kind':'reference_fixture','upstream':ref})
        config = 'schema_version=1\nname="input closure"\n[[steps]]\nid="check"\noperation="verify_study"\ninput_file="'+Path(source['json']).name+'"\n'
        self.config.write_text(config)
        job = self.job(); self.both()
        path = Path(leaf['json']); path.write_bytes(path.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError, 'changed'):
            build_library_cached(self.store, CARDS)
        with self.assertRaisesRegex(ValueError, 'changed'):
            w.workflow_status(self.store, job['job_id'])


if __name__ == '__main__':
    unittest.main()
