from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from digalpha.cli import main
from digalpha.storage_audit import inspect_storage


class StorageAccountingTests(unittest.TestCase):
    def test_missing_store_is_reported_without_creation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)/'absent'; output=io.StringIO()
            with redirect_stdout(output): self.assertEqual(main(['--store',str(root),'storage']),0)
            record=json.loads(output.getvalue())
            self.assertFalse(root.exists()); self.assertFalse(record['store_exists'])
            self.assertEqual(record['used_bytes'],0); self.assertEqual(record['remaining_bytes'],32*1024**2)

    def test_accounting_includes_unknown_and_nested_files_without_reading_payloads(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); (root/'nested').mkdir()
            payloads={'run-example.json':b'1234567','run-example.html':b'123',
                      'plan-example.json':b'1','workflow-example.json':b'22',
                      'library-cache.json':b'1234','library.html':b'12','.pending-test':b'1',
                      'unknown.bin':b'12345','nested/source.CSV':b'123456','.write.lease':b''}
            for name,value in payloads.items(): (root/name).write_bytes(value)
            before={name:(root/name).read_bytes() for name in payloads}
            with patch.object(Path,'open',side_effect=AssertionError('must not open a payload')):
                result=inspect_storage(root,100)
            self.assertEqual(result['used_bytes'],sum(map(len,payloads.values())))
            self.assertEqual(result['used_bytes'],sum(c['bytes'] for c in result['categories'].values()))
            self.assertEqual(result['categories']['other'],{'files':1,'bytes':5})
            self.assertEqual(result['raw_cache_bytes'],6); self.assertTrue(result['raw_data_persisted'])
            self.assertEqual(result['rebuildable_index_bytes'],6)
            self.assertEqual(result['largest_files'][0],{'file':'run-example.json','bytes':7})
            self.assertEqual(before,{name:(root/name).read_bytes() for name in payloads})

    def test_over_budget_and_zero_byte_raw_candidate_are_not_hidden(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); (root/'oversize.bin').write_bytes(b'123456'); (root/'empty.csv').touch()
            record=inspect_storage(root,5)
            self.assertEqual(record['status'],'over_budget'); self.assertEqual(record['remaining_bytes'],0)
            self.assertTrue(record['raw_data_persisted']); self.assertEqual(record['raw_cache_bytes'],0)
            self.assertEqual(inspect_storage(root,6)['status'],'at_budget')
            for limit in (True,0,32*1024**2+1):
                with self.assertRaises(ValueError): inspect_storage(root,limit)

    def test_symlink_and_non_directory_roots_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); file=root/'file'; file.touch()
            with self.assertRaises(ValueError): inspect_storage(file)
            with patch.object(Path,'is_symlink',return_value=True),self.assertRaises(ValueError): inspect_storage(root)
            from digalpha.storage_audit import _reject_link
            with patch.object(Path,'is_symlink',return_value=False),patch.object(Path,'lstat',return_value=SimpleNamespace(st_file_attributes=1024)), \
                    patch('digalpha.storage_audit.stat.FILE_ATTRIBUTE_REPARSE_POINT',1024,create=True),self.assertRaises(ValueError):
                _reject_link(root)

    def test_largest_list_is_bounded_and_directory_content_does_not_affect_source_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); store=root/'research'; store.mkdir(); (root/'source.txt').write_bytes(b'x'*100)
            for i in range(20): (store/f'{i:02d}.bin').write_bytes(b'x'*i)
            record=inspect_storage(store)
            self.assertEqual(record['used_bytes'],sum(range(20)))
            self.assertEqual(len(record['largest_files']),10)
            self.assertEqual([r['bytes'] for r in record['largest_files']],list(range(19,9,-1)))


if __name__=='__main__': unittest.main()
