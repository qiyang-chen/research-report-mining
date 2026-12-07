import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout, redirect_stderr

from digalpha.cli import main
from digalpha.doctor import inspect_store
from digalpha.integrity import read_bounded_json, strict_json_loads, validate_artifact_name
from digalpha.network import network_policy, request_bytes
from digalpha.replay import replay_report
from digalpha.research_contracts import research_contract, validate_research_coverage
from digalpha.storage import BoundedStore
from test_seasonality_study import fixture


class OperationalBoundaryTests(unittest.TestCase):
    def test_portable_names_reject_devices_ads_paths_and_batch_case_collisions(self):
        for name in ('../a.json','a/b.json','a\\b.json','a.json:stream','nul','CON.txt','COM1.json','lpt9','a.','a ','.hidden','a?b'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_artifact_name(name)
        with tempfile.TemporaryDirectory() as tmp:
            store=BoundedStore(Path(tmp))
            with self.assertRaises(ValueError):
                store.write_bundle({'A.json':'{}','a.json':'{}'})
            self.assertEqual(list(Path(tmp).iterdir()),[])
            store.write_bundle({'run-20261207T000000Z-12345678.json':'{}'})

    def test_strict_json_rejects_duplicate_nonfinite_and_overflow_at_replay_entry(self):
        for text in ('{"kind":1,"kind":2}','{"x":NaN}','{"x":Infinity}','{"x":1e309}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                strict_json_loads(text)
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp)/'report.json'; p.write_text(text)
                with patch('digalpha.replay.verify_seasonality', side_effect=AssertionError('must reject before compute')):
                    with self.assertRaises(ValueError):
                        replay_report(p)

    def test_read_limits_symlinks_and_object_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'report.json'; p.write_text('{"valid":true}')
            self.assertEqual(read_bounded_json(p)[0],{'valid':True})
            with self.assertRaises(ValueError): read_bounded_json(p,maximum=3)
            with patch.object(Path,'is_symlink',return_value=True), self.assertRaises(ValueError): read_bounded_json(p)
            p.write_text('[1,2]')
            with self.assertRaises(ValueError): read_bounded_json(p)

    def test_all_payloads_are_staged_before_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            store=BoundedStore(Path(tmp)); real_open=Path.open; opened=0
            def failing_open(path,*args,**kwargs):
                nonlocal opened
                if path.name.startswith('.pending-') and args and args[0]=='xb':
                    opened+=1
                    if opened==2: raise OSError('simulated disk write failure')
                return real_open(path,*args,**kwargs)
            with patch.object(Path,'open',failing_open), self.assertRaises(OSError):
                store.write_bundle({'first.json':'{}','second.html':'<html></html>'})
            self.assertEqual({p.name for p in Path(tmp).iterdir()},{'.write.lease'})

    def test_partial_publication_is_visible_to_doctor_and_never_deleted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); store=BoundedStore(root); real_replace=Path.replace; calls=0
            identifier='run-20261207T000000Z-12345678'
            def failing_replace(path,target):
                nonlocal calls
                calls+=1
                if calls==2: raise OSError('simulated second publication failure')
                return real_replace(path,target)
            with patch.object(Path,'replace',failing_replace), self.assertRaises(OSError):
                store.write_bundle({identifier+'.json':json.dumps({'run_id':identifier,'kind':'fixture'}),identifier+'.html':'html'})
            before={p.name:p.read_bytes() for p in root.iterdir()}
            result=inspect_store(root)
            self.assertEqual(result['status'],'needs_attention')
            self.assertEqual(result['issues'][0]['issue'],'incomplete_report_pair')
            self.assertEqual(before,{p.name:p.read_bytes() for p in root.iterdir()})

    def test_workflow_network_policy_is_default_deny_and_nested_scope_cannot_widen(self):
        allowed='https://example.test/approved'
        with patch('digalpha.network.build_opener',side_effect=RuntimeError('network sentinel')) as opener:
            with network_policy():
                with self.assertRaisesRegex(ValueError,'forbidden'): request_bytes(allowed)
                with network_policy(True,[allowed]), self.assertRaisesRegex(ValueError,'forbidden'): request_bytes(allowed)
            opener.assert_not_called()
            with network_policy(True,[allowed]):
                with self.assertRaisesRegex(ValueError,'forbidden'): request_bytes(allowed,data=b'no POST')
                with self.assertRaisesRegex(ValueError,'forbidden'): request_bytes('https://elsewhere.test')
                with self.assertRaisesRegex(RuntimeError,'network sentinel'): request_bytes(allowed)
            self.assertEqual(opener.call_count,1)

    def test_scientific_contract_is_versioned_detached_and_gate_rejects_missing_data(self):
        contract=research_contract('seasonality_study')
        self.assertEqual(len(contract['sha256']),64)
        contract['specification']['definitions'].clear()
        self.assertEqual(len(research_contract('seasonality_study')['specification']['definitions']),8)
        frame=fixture(); audit=validate_research_coverage(frame,'synthetic_seasonality')
        self.assertEqual(audit['input_months'],687)
        self.assertEqual(audit['warmup_months']+audit['unused_predevelopment_months']+audit['development_months']+audit['evaluation_months'],687)
        self.assertEqual(audit['missing_return_cells'],0)
        frame.iloc[240,0]=float('nan')
        with self.assertRaises(ValueError): validate_research_coverage(frame,'synthetic_seasonality')

    def test_doctor_does_not_create_missing_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'absent'
            with redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
                self.assertEqual(main(['--store',str(root),'doctor']),2)
            self.assertFalse(root.exists())


if __name__=='__main__':
    unittest.main()
