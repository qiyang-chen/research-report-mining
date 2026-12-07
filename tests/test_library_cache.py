import copy
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from digalpha.cli import main
from digalpha.library import build_library
from digalpha.library_benchmark import benchmark_library, library_digest
from digalpha.library_cache import CACHE_NAME, build_library_cached
from digalpha.report import render_report
from digalpha.storage import BoundedStore


def catalog():
    return {'sources': [], 'factors': [{'id': 'candidate', 'name': 'Candidate', 'source_ids': [],
                                       'status': 'implemented_research', 'formula': 'original'}]}


def fixture():
    return {'kind': 'stock_factor_research', 'run_id': 'run-fixture', 'split_date': '2020-01-01',
            'catalog_snapshot': catalog(),
            'factors': {'candidate': {'train': {'metrics': {'periods': 20, 'sharpe_zero_rf': 0.1}},
                                     'holdout': {'metrics': {'periods': 10, 'sharpe_zero_rf': 0.2},
                                                 'periods': [{'unused_path': 'not cached'}] * 1000}, 'flags': []}}}


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = BoundedStore(Path(self.temp.name))
        self.source = self.store.root / 'run-fixture.json'
        self.source.write_text(json.dumps(fixture()), encoding='utf-8')
        self.source.with_suffix('.html').write_text('<html>fixture</html>')

    def tearDown(self):
        self.temp.cleanup()

    def compare(self):
        full = build_library(self.store, catalog())
        cached = build_library_cached(self.store, catalog())
        self.assertEqual(library_digest(full), library_digest(cached))
        self.assertEqual(render_report(full), render_report(cached))
        return cached

    def test_cold_warm_parity_hashes_all_bytes_omits_paths_and_preserves_source(self):
        original = self.source.read_bytes()
        cold = self.compare()
        warm = self.compare()
        self.assertEqual(cold['cache_stats']['source_reports_parsed'], 1)
        self.assertEqual(warm['cache_stats']['source_reports_parsed'], 0)
        self.assertEqual(warm['cache_stats']['projection_hits'], 1)
        self.assertEqual(warm['cache_stats']['source_bytes_hashed'], len(original))
        self.assertEqual(warm['cache_stats']['cache_write'], 'unchanged')
        self.assertNotIn('unused_path', (self.store.root / CACHE_NAME).read_text())
        self.assertEqual(self.source.read_bytes(), original)

    def test_same_size_same_timestamp_edit_is_detected(self):
        before = self.compare()
        stat = self.source.stat()
        payload = self.source.read_bytes().replace(b'"sharpe_zero_rf": 0.2', b'"sharpe_zero_rf": 0.9')
        self.source.write_bytes(payload)
        os.utime(self.source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.assertEqual(self.source.stat().st_size, stat.st_size)
        after = self.compare()
        self.assertEqual(after['cache_stats']['source_reports_parsed'], 1)
        self.assertNotEqual(before['entries'], after['entries'])

    def test_add_and_remove_fixture_updates_inventory_with_one_decode(self):
        self.compare()
        extra = self.store.root / 'run-extra.json'
        extra.write_text(json.dumps({'kind': 'engineering_check', 'run_id': 'run-extra', 'large_unused': list(range(3000))}))
        result = self.compare()
        self.assertEqual(result['cache_stats']['source_reports_parsed'], 1)
        self.assertEqual(result['cache_stats']['projection_hits'], 1)
        extra.unlink()  # Test-owned temporary fixture; never delete real research.
        result = self.compare()
        self.assertNotIn('run-extra', result['runs'])
        self.assertNotIn('run-extra.json', json.loads((self.store.root / CACHE_NAME).read_text())['records'])

    def test_corrupt_or_modified_cache_rebuilds_from_sources(self):
        self.compare()
        path = self.store.root / CACHE_NAME
        for payload in ('{broken', '[]', '{"kind":"wrong"}'):
            path.write_text(payload)
            result = self.compare()
            self.assertEqual(result['cache_stats']['cache_load'], 'invalid_rebuilt')
            self.assertEqual(result['cache_stats']['source_reports_parsed'], 1)
        cache = json.loads(path.read_text())
        cache['records']['run-fixture.json']['projection']['flags'] = ['corrupted']
        path.write_text(json.dumps(cache))
        self.assertEqual(self.compare()['cache_stats']['cache_load'], 'invalid_rebuilt')

    def test_code_change_invalidates_cache_catalog_change_reuses_source_projection(self):
        self.compare()
        with patch('digalpha.library_cache._code_digest', return_value='new-code'):
            self.assertEqual(self.compare()['cache_stats']['cache_load'], 'invalid_rebuilt')
        self.compare()
        changed = copy.deepcopy(catalog())
        changed['factors'][0]['formula'] = 'new formula'
        cached = build_library_cached(self.store, changed)
        self.assertEqual(cached['cache_stats']['projection_hits'], 1)
        self.assertEqual(library_digest(cached), library_digest(build_library(self.store, changed)))

    def test_plan_and_prior_index_snapshot_are_projected_without_bulk_content(self):
        plan = {'plan_id': 'plan-fixture', 'candidate_definitions': {'one': {'trace': [1] * 200}},
                'holdout_first_signal': '2020-01-01', 'holdout_last_exit': '2021-01-01'}
        (self.store.root / 'plan-fixture.json').write_text(json.dumps(plan))
        (self.store.root / 'run-index.json').write_text(json.dumps({'kind': 'factor_evidence_library', 'entries': [1] * 1000}))
        result = self.compare()
        self.assertEqual(result['unresolved_plans'][0]['candidate_count'], 1)
        projections = json.loads((self.store.root / CACHE_NAME).read_text())['records']
        self.assertEqual(projections['run-index.json']['projection'], {'kind': 'factor_evidence_library'})
        self.assertEqual(projections['plan-fixture.json']['projection']['candidate_definitions'], {'one': None})

    def test_over_budget_cache_falls_back_without_losing_results(self):
        self.store.max_bytes = self.source.stat().st_size + 1
        result = self.compare()
        self.assertEqual(result['cache_stats']['cache_write'], 'skipped_budget')
        self.assertFalse((self.store.root / CACHE_NAME).exists())

    def test_source_bound_is_enforced_even_with_cached_projection(self):
        self.compare()
        self.source.write_bytes(b' ' * (2 * 1024**2 + 1))
        with self.assertRaisesRegex(ValueError, 'oversized'):
            build_library_cached(self.store, catalog())

    def test_cli_fixed_view_no_cache_and_explicit_snapshots(self):
        def invoke(*args):
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(main(['--store', str(self.store.root), 'library', *args]), 0)
            return json.loads(output.getvalue())
        first = invoke('--view')
        self.assertEqual(first['view_status'], 'updated')
        original = self.source.read_bytes()
        before = (self.store.root / 'library.html').stat().st_mtime_ns
        self.assertEqual(invoke('--view')['view_status'], 'unchanged')
        self.assertEqual((self.store.root / 'library.html').stat().st_mtime_ns, before)
        self.assertEqual(invoke('--no-cache')['cache_stats']['mode'], 'disabled')
        self.assertEqual(len(list(self.store.root.glob('run-*.json'))), 1)
        self.assertTrue(Path(invoke('--report')['json']).is_file())
        self.assertEqual(len(list(self.store.root.glob('run-*.json'))), 2)
        self.assertEqual(self.source.read_bytes(), original)

    def test_benchmark_verifies_whole_output_and_keeps_sources(self):
        original = self.source.read_bytes()
        report = benchmark_library(self.store, catalog(), repeats=1)
        self.assertTrue(report['equivalence_verified'])
        self.assertEqual(report['warm_cache_stats']['source_reports_parsed'], 0)
        self.assertGreater(report['speedup'], 0)
        self.assertEqual(self.source.read_bytes(), original)


class DerivedStorageTests(unittest.TestCase):
    def test_peak_budget_includes_old_and_new_and_failure_preserves_old(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = BoundedStore(Path(tmp), max_bytes=10)
            store.replace_derived('library-cache.json', 'a' * 6)
            self.assertEqual(store.replace_derived('library-cache.json', 'b' * 6, optional=True)['status'], 'skipped_budget')
            self.assertEqual((store.root / CACHE_NAME).read_text(), 'a' * 6)
            with self.assertRaisesRegex(ValueError, 'budget'):
                store.replace_derived('library.html', 'b' * 6)
            store.max_bytes = 100
            with patch.object(Path, 'replace', side_effect=OSError('simulated replace failure')):
                with self.assertRaisesRegex(OSError, 'simulated'):
                    store.replace_derived(CACHE_NAME, 'new data')
            self.assertEqual((store.root / CACHE_NAME).read_text(), 'a' * 6)
            self.assertEqual({p.name for p in store.root.iterdir()}, {CACHE_NAME, '.write.lease'})

    def test_only_reserved_derived_names_may_be_replaced_and_size_is_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = BoundedStore(Path(tmp))
            for name in ('run-original.json', 'plan-original.json', '../library.html', '.write.lock'):
                with self.assertRaisesRegex(ValueError, 'reserved'):
                    store.replace_derived(name, 'data')
            self.assertEqual(store.replace_derived(CACHE_NAME, 'x' * (2 * 1024**2 + 1), optional=True)['status'], 'skipped_oversized')
            with self.assertRaisesRegex(ValueError, '2 MiB'):
                store.replace_derived('library.html', 'x' * (2 * 1024**2 + 1))


if __name__ == '__main__':
    unittest.main()
