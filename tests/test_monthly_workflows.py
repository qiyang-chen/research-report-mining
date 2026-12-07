import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from digalpha.factor_mixture import run_factor_mixture
from digalpha.size_momentum import run_size_momentum
from digalpha.monthly_operations import load_mixture_input,coverage
from digalpha.operation_registry import operation_registry
from digalpha.research_contracts import research_contract
from digalpha.report import save_report
from digalpha.storage import BoundedStore
from digalpha.workflows import run_workflow,validate_workflow
from test_factor_mixture import fixture as mixture_fixture
from test_size_momentum import monthly_fixture


class MonthlyWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name); self.store=BoundedStore(self.root/'store'); self.config=self.root/'job.toml'

    def test_four_studies_and_independent_replays_share_contracts_inputs_and_resume(self):
        sources={}
        for name,run,frame in [('mixture',run_factor_mixture,mixture_fixture()),('size',run_size_momentum,monthly_fixture())]:
            record=run(frame,repeats=99); record['data_kind']='synthetic'
            sources[name]=Path(save_report(self.store,record)['json']).name
        text='schema_version=1\nname="registered monthly chain"\n'
        for identifier,operation,source in [('mixture','factor_mixture','mixture'),('size','size_momentum','size'),
                                             ('hedge','size_hedge',None),('controls','hedge_controls',None)]:
            text+='[[steps]]\nid="'+identifier+'"\noperation="'+operation+'"\n'
            text+=('input_file="'+sources[source]+'"\n') if source else 'input_step="size"\n'
            text+='[steps.parameters]\nbootstrap_repeats=99\n'
            text+='[[steps]]\nid="verify_'+identifier+'"\noperation="verify_study"\ninput_step="'+identifier+'"\n'
        self.config.write_text(text)
        with patch('digalpha.network.build_opener',side_effect=AssertionError('offline operation reached network')):
            result=run_workflow(self.store,self.config)
        self.assertEqual(len(result['completed_steps']),8)
        for name in ('mixture','size','hedge','controls'):
            record=json.loads((self.store.root/result['outputs'][name][0]['file']).read_text())
            self.assertEqual(record['data_kind'],'synthetic')
            self.assertEqual(record['coverage_audit']['status'],'passed')
            self.assertEqual(record['data_identity']['download_bytes'],0)
            self.assertEqual(record['research_contract'],research_contract({'mixture':'factor_mixture','size':'size_momentum',
                                                                           'hedge':'size_hedge','controls':'hedge_controls'}[name]))
            replay=json.loads((self.store.root/result['outputs']['verify_'+name][0]['file']).read_text())
            self.assertEqual(replay['network_calls'],0)
        baseline={p.name:p.read_bytes() for p in self.store.root.iterdir()}
        with patch('digalpha.workflows._execute_step',side_effect=AssertionError('committed work repeated')):
            again=run_workflow(self.store,self.config,resume=result['job_id'])
        self.assertEqual(again['reused_completed_steps'],8)
        self.assertEqual(baseline,{p.name:p.read_bytes() for p in self.store.root.iterdir()})

    def test_registry_is_detached_and_dependencies_require_the_right_input_kind(self):
        registry=operation_registry(); registry['factor_mixture']['parameters'].clear()
        self.assertEqual(operation_registry()['factor_mixture']['parameters'],['bootstrap_repeats'])
        self.config.write_text('schema_version=1\nname="bad dependency"\n[[steps]]\nid="source"\noperation="synthetic_seasonality"\n'
                               '[[steps]]\nid="hedge"\noperation="size_hedge"\ninput_step="source"\n')
        with self.assertRaisesRegex(ValueError,'incompatible'):
            validate_workflow(self.config)
        self.assertEqual(list(self.store.root.iterdir()),[])

    def test_input_trace_rejects_coercion_bad_calendar_and_digest_changes(self):
        record=run_factor_mixture(mixture_fixture(),repeats=99)
        path=Path(save_report(self.store,record)['json']); record=json.loads(path.read_text())
        for mutate in (lambda r:r['input_trace']['values'][0].__setitem__(0,True),
                       lambda r:r['input_trace']['months'].__setitem__(0,'1964-01-01'),
                       lambda r:r['input_trace']['values'][0].__setitem__(0,.999)):
            changed=copy.deepcopy(record); mutate(changed); path.write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                load_mixture_input(path)
        frame=mixture_fixture(); frame.iloc[100,0]=float('nan')
        with self.assertRaises(ValueError): coverage(frame,'factor_mixture')

    def test_coverage_uses_each_scientific_protocols_actual_phase_boundaries(self):
        frame=monthly_fixture()
        expected={'size_momentum':{'historical':600,'bridge':36,'evaluation':36},
                  'size_hedge':{'calibration':312,'bridge':324,'evaluation':36},
                  'hedge_controls':{'input_prehistory':312,'development_targets':324,'evaluation':36}}
        for operation,phases in expected.items():
            audit=coverage(frame,operation)
            self.assertEqual(audit['phase_months'],phases)
            self.assertEqual(sum(phases.values()),audit['input_months'])
        self.assertEqual(coverage(mixture_fixture(),'factor_mixture')['phase_months'],
                         {'calibration':312,'bridge':324,'evaluation':117})


if __name__=='__main__': unittest.main()
