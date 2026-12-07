import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.check_release import GATES,ROOT,acceptance_status,environment_gate,validate_profile,soak_gate,scientific_equal,coverage_phase_counts
from digalpha.evidence import EvidenceGate
from digalpha.report import save_report
from digalpha.storage import BoundedStore
from digalpha import workflows as w
from test_crash_recovery import CONFIG,RECORD


class ReleaseAcceptanceTests(unittest.TestCase):
    def test_coverage_acceptance_counts_calendar_entries_and_rejects_inconsistent_metadata(self):
        months=[f'{year}-{month:02d}' for year in (2017,2018) for month in range(1,13)]
        phases={'mixture':{'calibration':312,'bridge':324,'evaluation':24},
                'size':{'historical':600,'bridge':36,'evaluation':24},
                'hedge':{'calibration':312,'bridge':324,'evaluation':24},
                'controls':{'input_prehistory':312,'development_targets':324,'evaluation':24}}
        for step,expected in phases.items():
            record={'evaluation_months':months,'coverage_audit':{'schema_version':2,'phase_months':expected,
                    'input_months':660,'evaluation_months':24}}
            self.assertEqual(coverage_phase_counts(record,step),expected)
            for mutate in (lambda r:r.update(evaluation_months=24),
                           lambda r:r['evaluation_months'].__setitem__(1,'2017-01'),
                           lambda r:r['coverage_audit'].update(evaluation_months=23),
                           lambda r:r['coverage_audit'].update(input_months=659),
                           lambda r:r['coverage_audit']['phase_months'].update(evaluation=23),
                           lambda r:r['coverage_audit'].update(schema_version=2.0)):
                bad=copy.deepcopy(record); mutate(bad)
                with self.assertRaises(ValueError): coverage_phase_counts(bad,step)

    def test_scientific_comparison_rejects_missing_fields_boolean_coercion_and_changed_cost(self):
        baseline={'costs':[.01,.03],'metrics':{'sharpe':.2},'valid':True}
        self.assertEqual(scientific_equal(baseline,copy.deepcopy(baseline)),4)
        for mutate in (lambda d:d.pop('costs'),lambda d:d.update(valid=1),
                       lambda d:d['costs'].__setitem__(0,.02),lambda d:d['costs'].append(.04)):
            changed=copy.deepcopy(baseline); mutate(changed)
            with self.assertRaises(ValueError): scientific_equal(baseline,changed)
    def test_missing_failed_unknown_or_skipped_gate_cannot_pass(self):
        good={k:{'status':'passed'} for k in GATES}
        self.assertEqual(acceptance_status(good),'passed')
        for key in GATES:
            for status in ('failed','not_run','skipped'):
                bad=copy.deepcopy(good); bad[key]['status']=status
                self.assertEqual(acceptance_status(bad),'failed')
            bad=copy.deepcopy(good); del bad[key]
            self.assertEqual(acceptance_status(bad),'failed')
        self.assertEqual(acceptance_status({**good,'invented_gate':{'status':'passed'}}),'failed')

    def test_profile_cannot_silently_weaken_budget_iterations_or_input_identity(self):
        original=json.loads((ROOT/'release-profile.json').read_text())
        validate_profile(original)
        for mutate in (lambda p:p.update(storage_limit_bytes=64*1024**2),
                       lambda p:p.update(minimum_soak_jobs=1),
                       lambda p:p.update(minimum_soak_jobs=True),
                       lambda p:p.update(restoration_replays=['../outside.json']),
                       lambda p:p.update(restoration_replays=[{}]),
                       lambda p:p['runtime'].update(platform='elsewhere')):
            bad=copy.deepcopy(original); mutate(bad)
            with self.assertRaises(ValueError): validate_profile(bad)
        bad=copy.deepcopy(original); bad['runtime']['python']='0.0.0'
        with self.assertRaisesRegex(ValueError,'differs'): environment_gate(bad)

    def test_short_test_of_real_soak_runner_repeats_numerical_audit_and_cleans_up(self):
        with patch('digalpha.network.build_opener',side_effect=AssertionError('no networking')):
            result=soak_gate(2)
        self.assertEqual(result['jobs'],2)
        self.assertEqual(result['verified_workflows'],3)
        self.assertTrue(result['all_numerical_audits_identical'])
        self.assertTrue(result['temporary_artifacts_cleaned'])
        self.assertLess(result['final_store_bytes'],32*1024**2)

    def test_shared_reference_hashing_is_deduplicated_only_within_one_verification_pass(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); store=BoundedStore(root/'store'); config=root/'job.toml'
            source=Path(save_report(store,{'kind':'fixture_input'})['json'])
            config.write_text('schema_version=1\nname="shared immutable input"\n[[steps]]\nid="verify"\noperation="verify_study"\ninput_file="'+source.name+'"\n')
            with patch.object(w,'_execute_step',side_effect=lambda store,*args:save_report(store,RECORD)):
                for _ in range(3): w.run_workflow(store,config)
            with patch.object(w,'_reference',wraps=w._reference) as reference:
                EvidenceGate(store)
            self.assertEqual(sum(c.args[1]==source.name for c in reference.call_args_list),1)
            source.write_bytes(source.read_bytes()+b' ')
            with self.assertRaisesRegex(ValueError,'changed'):
                EvidenceGate(store)


if __name__=='__main__': unittest.main()
