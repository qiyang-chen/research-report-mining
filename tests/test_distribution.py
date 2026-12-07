"""Delivery gate catches broken resources, metadata and import side effects."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from tools.check_distribution import (GUARD_SOURCE, _run, offline_environment,
                                      project_metadata, verify_wheel)


EXPECTED = {'name':'digalpha', 'version':'1.2.3', 'requires_python':'>=3.11'}
CATALOG = b'{"sources":[],"factors":[]}'


def wheel_fixture(path, *, version='1.2.3', catalog=CATALOG, entry='digalpha.cli:main',
                  omitted=(), extra=None):
    metadata = 'digalpha-1.2.3.dist-info/'
    members = {'digalpha/__init__.py':b'__version__ = "1.2.3"\n',
               'digalpha/__main__.py':b'pass\n', 'digalpha/catalog.json':catalog,
               metadata+'METADATA':('Metadata-Version: 2.3\nName: digalpha\nVersion: '+version
                                     +'\nRequires-Python: >=3.11\n').encode(),
               metadata+'entry_points.txt':('[console_scripts]\ndigalpha = '+entry+'\n').encode()}
    for name in omitted:
        members.pop(name)
    members.update(extra or {})
    with zipfile.ZipFile(path, 'w') as archive:
        for name, value in members.items():
            archive.writestr(name, value)


class WheelContractTests(unittest.TestCase):
    def test_catalog_and_metadata_survive_wheel_boundary(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'fixture.whl'
            wheel_fixture(path)
            result = verify_wheel(path, EXPECTED, CATALOG)
            self.assertEqual(result['wheel_members'], 5)
            self.assertEqual(result['wheel_bytes'], path.stat().st_size)
            self.assertEqual(len(result['catalog_sha256']), 64)

    def test_missing_catalog_wrong_version_and_broken_entry_point_fail(self):
        cases = [{'omitted':['digalpha/catalog.json']}, {'version':'9.9.9'},
                 {'catalog':b'{"sources":[],"factors":["unexpected"]}'},
                 {'entry':'missing.module:main'}]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'fixture.whl'
            for case in cases:
                with self.subTest(case=case):
                    wheel_fixture(path, **case)
                    with self.assertRaises(ValueError):
                        verify_wheel(path, EXPECTED, CATALOG)

    def test_research_data_and_unsafe_paths_are_not_shipped(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'fixture.whl'
            for name in ('.digalpha/run.json', '../outside.txt', '/absolute.txt'):
                with self.subTest(member=name):
                    wheel_fixture(path, extra={name:b'do not ship'})
                    with self.assertRaises(ValueError):
                        verify_wheel(path, EXPECTED, CATALOG)

    def test_source_version_checked_without_executing_package(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); package = root/'digalpha'; package.mkdir()
            marker = root/'import-was-executed'
            (root/'pyproject.toml').write_text(
                '[project]\nname="digalpha"\nversion="1.2.3"\nrequires-python=">=3.11"\n'
                '[project.scripts]\ndigalpha="digalpha.cli:main"\n', encoding='utf-8')
            initializer = package/'__init__.py'
            initializer.write_text('__version__="1.2.3"\n'
                + f'__import__("pathlib").Path({str(marker)!r}).write_text("wrong")\n', encoding='utf-8')
            self.assertEqual(project_metadata(root), EXPECTED)
            self.assertFalse(marker.exists())
            initializer.write_text('__version__="2.0.0"\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'version declarations'):
                project_metadata(root)


class OfflineDeliveryGuardTests(unittest.TestCase):
    def test_environment_drops_index_configuration_and_checkout_pythonpath(self):
        with patch.dict(os.environ, {'PIP_INDEX_URL':'https://unused.invalid',
                                     'PIP_EXTRA_INDEX_URL':'https://unused2.invalid',
                                     'PYTHONPATH':'checkout-to-exclude'}):
            env = offline_environment(Path('guard'), Path('installed'), readonly=True)
        self.assertNotIn('PIP_INDEX_URL', env)
        self.assertNotIn('PIP_EXTRA_INDEX_URL', env)
        self.assertEqual(env['PIP_NO_INDEX'], '1')
        self.assertEqual(env['PIP_CONFIG_FILE'], os.devnull)
        self.assertNotIn('checkout-to-exclude', env['PYTHONPATH'])
        self.assertEqual(env['PYTHONNOUSERSITE'], '1')

    def test_readonly_child_allows_reads_but_caught_writes_and_network_events_fail(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); guard = root/'guard'; work = root/'work'
            guard.mkdir(); work.mkdir()
            (guard/'sitecustomize.py').write_text(GUARD_SOURCE, encoding='utf-8')
            (work/'existing.txt').write_text('read-only input', encoding='utf-8')
            env = offline_environment(guard, readonly=True)
            result = _run(['-c', 'import pathlib,sys; assert sys._digalpha_distribution_guard; print(pathlib.Path("existing.txt").read_text())'], cwd=work, env=env)
            self.assertEqual(result.strip(), 'read-only input')
            operations = ['open("unexpected.txt", "w")',
                          '__import__("pathlib").Path("unexpected-dir").mkdir()',
                          '__import__("subprocess").run([__import__("sys").executable,"-c","pass"])',
                          '__import__("sys").audit("socket.connect", None, ("example.invalid", 80))']
            for operation in operations:
                code = 'try:\n '+operation+'\nexcept RuntimeError:\n pass\nprint("caught")\n'
                with self.subTest(operation=operation), self.assertRaisesRegex(RuntimeError, 'audit violation'):
                    _run(['-c', code], cwd=work, env=env)
            self.assertEqual(sorted(p.name for p in work.iterdir()), ['existing.txt'])

    def test_standard_platform_identification_works_inside_readonly_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); guard=root/'guard'; work=root/'work'; guard.mkdir(); work.mkdir()
            (guard/'sitecustomize.py').write_text(GUARD_SOURCE,encoding='utf-8')
            environment=offline_environment(guard,readonly=True)
            result=_run(['-c','import platform,sys; assert sys._digalpha_distribution_guard; print(platform.machine())'],
                        cwd=work,env=environment)
            self.assertTrue(result.strip()); self.assertEqual(list(work.iterdir()),[])

    def test_unit_runner_fails_even_if_test_catches_denied_network_event(self):
        # Emits an audit event only: no socket or DNS request is made even if a
        # future regression removes the guard from the runner.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); (root/'tests').mkdir()
            (root/'tests'/'test_network_attempt.py').write_text(
                'import sys,unittest\nclass T(unittest.TestCase):\n'
                ' def test_denied(self):\n'
                '  try: sys.audit("socket.connect", None, ("example.invalid", 80))\n'
                '  except RuntimeError: pass\n', encoding='utf-8')
            script = Path(__file__).resolve().parents[1]/'tools'/'check_distribution.py'
            environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8')
            # The child must exercise the unit runner's own guard.
            environment.pop('PYTHONPATH', None)
            result = subprocess.run([sys.executable, '-B', str(script), '--unit-tests',
                                     '--source-root', str(root)], cwd=root, env=environment,
                                    capture_output=True, text=True, encoding='utf-8', timeout=30)
            self.assertEqual(result.returncode, 1, result.stdout+result.stderr)
            self.assertIn('Network attempts during unit tests: socket.connect', result.stderr)


if __name__ == '__main__':
    unittest.main()
