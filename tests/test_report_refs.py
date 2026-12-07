import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from digalpha.report_refs import read_report_reference, resolve_report_reference


class ReportReferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.path = self.root/'run-20200101T000000Z-deadbeef.json'
        self.record = {'kind': 'fixture', 'run_id': self.path.stem, 'value': 1}
        self.path.write_text(json.dumps(self.record), encoding='utf-8')

    def tearDown(self):
        self.temp.cleanup()

    def test_hash_reference_roundtrip_and_changed_content(self):
        record, reference = read_report_reference(self.path, 'fixture')
        self.assertEqual(record, self.record)
        self.assertEqual(resolve_report_reference(reference, self.root, 'fixture'), record)
        self.path.write_text(json.dumps({**self.record, 'value': 2}), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'content mismatch'):
            resolve_report_reference(reference, self.root, 'fixture')

    def test_traversal_identity_size_type_and_symlink_boundaries(self):
        _, ref = read_report_reference(self.path, 'fixture')
        for key, value in [('file', '../'+self.path.name), ('bytes', True), ('sha256', 'bad')]:
            with self.assertRaises(ValueError):
                resolve_report_reference({**ref, key: value}, self.root, 'fixture')
        with self.assertRaises(ValueError):
            read_report_reference(self.path, 'another-kind')
        with self.assertRaises(ValueError):
            read_report_reference(self.path, 'fixture', 8)
        with patch.object(Path, 'is_symlink', return_value=True), self.assertRaises(ValueError):
            read_report_reference(self.path, 'fixture')

    def test_rejects_duplicate_json_nonfinite_constant_and_overflow_number(self):
        base = json.dumps(self.record)[:-1]
        for tail in (',"value":2}', ',"extra":NaN}', ',"extra":1e309}'):
            self.path.write_text(base+tail, encoding='utf-8')
            with self.assertRaises(ValueError):
                read_report_reference(self.path, 'fixture')


if __name__ == '__main__':
    unittest.main()
