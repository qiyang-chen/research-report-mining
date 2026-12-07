import copy
import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from digalpha.cli import main
from digalpha.experiments import record_attempt_failure, register_study_plan
from digalpha.library import build_library, validate_catalog
from digalpha.report import render_report, save_report
from digalpha.sources import parse_registry, scan_research
from digalpha.storage import BoundedStore


def cards():
    return {'sources':[{'id':'source','title':'Source','url':'https://example.test/research'}],
            'factors':[{'id':'factor','name':'A factor','status':'implemented_research','formula':'new definition',
                        'source_ids':['source'],'parent':None}]}


def discovery(kind='stock', name='shared'):
    return {'kind':'factor_discovery_experiment', 'data_kind':kind,
            'candidate_definitions':{name:{'family':'momentum','source_id':'source'}, 'unused':{'family':'reversal'}},
            'development':{name:{'familywise_p':0.8,'selection_score':0.1,'active_periods':20},
                           'unused':{'familywise_p':1.0,'selection_score':-1,'active_periods':20}},
            'selected_using_development_only':name,'predeclared_reference':name,
            'paired_improvement_mean_ci':{'mean':0,'low_95':-0.01,'high_95':0.01},
            'holdout':{name:{'metrics':{'periods':24,'sharpe_zero_rf':0.3}}},
            'experiment_plan':{'plan_id':'plan-'+'1'*16,'prior_overlapping_holdout_plans':['earlier']}}


class LibraryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = BoundedStore(Path(self.temp.name))

    def tearDown(self):
        self.temp.cleanup()

    def write(self, number, record):
        identifier = f'run-fixture-{number}'
        record = {**record, 'run_id':identifier}
        self.store.write_bundle({identifier+'.json':json.dumps(record), identifier+'.html':'<html>fixture</html>'})
        return identifier

    def test_same_identifier_remains_separate_across_data_domains(self):
        for i, domain in enumerate(('stock','research_portfolio','synthetic')):
            self.write(i, discovery(domain))
        result = build_library(self.store,cards())
        entries = {r['key']:r for r in result['entries']}
        self.assertIn('stock.signal:shared', entries)
        self.assertIn('research_portfolio.signal:shared', entries)
        self.assertIn('synthetic.signal:shared', entries)
        self.assertTrue(all(e['outcome']=='synthetic_only' for e in entries['synthetic.signal:shared']['evidence']))
        self.assertTrue(all(e['phase']=='development' for e in entries['stock.signal:unused']['evidence']))
        self.assertTrue(all(r['holdout_reused_locally'] for r in result['runs'].values()))

    def test_saved_definition_versions_are_not_overwritten_by_current_catalog(self):
        for i, formula in enumerate(('older formula','second formula')):
            snapshot=cards(); snapshot['factors'][0]['formula']=formula
            self.write(i,{'kind':'synthetic_engineering_check','split_date':'2020-01-01','catalog_snapshot':snapshot,
                          'factors':{'factor':{'train':{'metrics':{'periods':20}},'holdout':{'metrics':{'periods':10}},'flags':[]}}})
        result = build_library(self.store,cards())
        row=next(r for r in result['entries'] if r['key']=='synthetic.signal:factor')
        self.assertEqual({v['formula'] for v in row['definitions'].values()},{'older formula','second formula'})
        self.assertTrue(all(e['definition_sha256'] in row['definitions'] for e in row['evidence']))
        definition_row=next(r for r in result['entries'] if r['key']=='catalog:factor')
        self.assertEqual(definition_row['related_entry_keys'],['synthetic.signal:factor'])
        self.assertEqual(definition_row['evidence'],[])
        self.assertIn('href="#entry-',render_report(result))

    def test_failed_book_has_evidence_without_invented_performance(self):
        self.write(1,{'kind':'beta_construction_study','data_kind':'research_portfolio',
                       'candidate_definitions':{'bad':{'source_id':'source'}},
                       'books':{'bad':{'metrics':None,'status':'failed_bankruptcy','failure':{'date':'2020-01-01','terminal_nav':-0.1}}}})
        result=build_library(self.store,cards())
        evidence=next(r for r in result['entries'] if r['id']=='bad')['evidence'][0]
        self.assertEqual(evidence['outcome'],'failed_bankruptcy')
        self.assertNotIn('metrics',evidence)
        self.assertIn('终止失败',render_report(result))

    def test_unresolved_plan_is_not_called_a_failure_and_observed_failure_links_it(self):
        plan=register_study_plan(self.store,{}, {'candidate':{}},{'source_scope':'test'},'2020-01-01','2021-12-31')
        initial=build_library(self.store,cards())
        self.assertEqual(initial['unresolved_plans'][0]['status'],'no_linked_result_unknown_completion')
        record_attempt_failure(self.store,plan,'fixture',ValueError('Observed input failure'))
        result=build_library(self.store,cards())
        self.assertEqual(result['unresolved_plans'],[])
        self.assertEqual(len(result['failed_attempts']),1)
        self.assertEqual(result['failed_attempts'][0]['plan_id'],plan['plan_id'])
        self.assertEqual(result['evidence_count'],0)

    def test_library_does_not_modify_records_or_ingest_its_own_snapshot(self):
        self.write(1,discovery())
        before={p.name:p.read_bytes() for p in self.store.root.iterdir()}
        first=build_library(self.store,cards())
        self.assertEqual(before,{p.name:p.read_bytes() for p in self.store.root.iterdir()})
        save_report(self.store,first)
        second=build_library(self.store,cards())
        self.assertEqual(first['entries'],second['entries'])
        self.assertEqual(first['evidence_count'],second['evidence_count'])
        self.assertEqual(second['ignored_non_factor_kinds']['factor_evidence_library'],1)

    def test_oversized_or_mismatched_records_are_rejected(self):
        (self.store.root/'run-big.json').write_bytes(b' '* (2*1024**2+1))
        with self.assertRaisesRegex(ValueError,'Oversized'):
            build_library(self.store,cards())
        (self.store.root/'run-big.json').write_text(json.dumps({'run_id':'different','kind':'x'}))
        with self.assertRaisesRegex(ValueError,'identifier'):
            build_library(self.store,cards())

    def test_catalog_missing_sources_and_cycles_are_rejected(self):
        bad=cards(); bad['factors'][0]['source_ids']=['missing']
        with self.assertRaisesRegex(ValueError,'Unknown source'):
            validate_catalog(bad)
        bad=cards(); bad['factors'][0]['parent']='factor'
        with self.assertRaisesRegex(ValueError,'Cycle'):
            validate_catalog(bad)
        bad=cards(); bad['factors'][0]['parent']='missing'
        with self.assertRaisesRegex(ValueError,'Unknown parent'):
            validate_catalog(bad)

    def test_html_escapes_untrusted_definitions_and_keeps_search_local(self):
        malicious=cards(); malicious['factors'][0]['name']='<script>alert(1)</script>'
        page=render_report(build_library(self.store,malicious))
        self.assertIn('&lt;script&gt;alert(1)&lt;/script&gt;',page)
        self.assertNotIn('<script>alert(1)</script>',page)
        self.assertIn('library-query',page)
        self.assertNotIn('fetch(',page)
        self.assertNotIn('src="https://',page)

    def test_cli_records_observed_failure_after_preregistration(self):
        with patch('digalpha.cli.run_discovery',side_effect=ValueError('Controlled calculation failure')), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            status=main(['--store',str(self.store.root),'discover','--days','1260','--assets','20'])
        self.assertEqual(status,2)
        failures=build_library(self.store,cards())['failed_attempts']
        self.assertEqual(len(failures),1)
        self.assertEqual(failures[0]['error_summary'],'Controlled calculation failure')


class SourceRegistryTests(unittest.TestCase):
    def payload(self):
        columns=['Acronym','Cat.Signal','Authors','Year','LongDescription','Journal','Cat.Data','Cat.Economic','Sign','Signal Rep Quality','T-Stat']
        stream=io.StringIO(); writer=csv.writer(stream); writer.writerow(columns)
        writer.writerow(['AAA','Predictor','Author','2000','First','JF','Price','momentum','1','1_good','0.2'])
        writer.writerow(['ZZZ','Placebo','Author','2001','Last','JF','Price','risk','-1','3_distant','99'])
        writer.writerow(['ACC','Predictor','Author','2002','Accounting','JF','Accounting','value','1','1_good','100'])
        return stream.getvalue().encode()

    def test_selection_is_bibliographic_and_does_not_use_tstat(self):
        record=parse_registry(self.payload(),limit=1)
        self.assertEqual(record['selected_entries'][0]['registry_id'],'AAA')
        self.assertEqual(record['registry_rows'],3)
        self.assertEqual(record['category_counts'],{'Accounting':1,'Price':2})
        self.assertIsNone(record['selected_entries'][0]['formula'])
        self.assertNotIn('T-Stat',json.dumps(record))

    def test_requested_signals_preserve_placebo_and_distant_labels(self):
        result=parse_registry(self.payload(),signals=['ZZZ','ACC'])
        by_id={row['registry_id']:row for row in result['selected_entries']}
        self.assertEqual(by_id['ZZZ']['registry_category'],'Placebo')
        self.assertEqual(by_id['ZZZ']['registry_replication_quality'],'3_distant')
        self.assertIn('/Placebos/ZZZ.py',by_id['ZZZ']['code_url'])
        with self.assertRaisesRegex(ValueError,'Unknown'):
            parse_registry(self.payload(),signals=['missing'])

    def test_scan_only_requests_one_bounded_metadata_resource(self):
        with patch('digalpha.sources.request_bytes',return_value=self.payload()) as request:
            record=scan_research(limit=2)
        request.assert_called_once()
        self.assertEqual(request.call_args.kwargs['max_bytes'],512*1024)
        self.assertEqual(len(record['registry_sha256']),64)
        self.assertFalse(record['raw_data_retained'])
        self.assertEqual(record['data_kind'],'research_metadata')

    def test_bad_schema_duplicate_identifier_and_bounds_fail(self):
        for payload in (b'Name\nAAA\n', self.payload().replace(b'ZZZ',b'AAA')):
            with self.assertRaises(ValueError):
                parse_registry(payload)
        with self.assertRaises(ValueError):
            parse_registry(self.payload(),limit=41)


if __name__=='__main__':
    unittest.main()
