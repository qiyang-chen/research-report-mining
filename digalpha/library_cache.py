"""Content-verified index projections. Cache no raw paths, monthly inputs or return arrays."""

import hashlib
import json
from pathlib import Path

from .library import build_library
from .integrity import strict_json_loads

CACHE_NAME = 'library-cache.json'
CACHE_LIMIT = 2 * 1024**2
BASE_KEYS = ('kind', 'run_id', 'created_utc', 'data_kind', 'provenance', 'engine_version',
             'implementation_sha256', 'workflow_context', 'artifact_publication', 'data_identity', 'experiment_plan', 'flags', 'reference', 'universe')
BOOK_KINDS = {'beta_construction_study', 'failed_beta_study', 'calendar_characteristic_study', 'momentum_path_study'}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _code_digest():
    digest = hashlib.sha256()
    for name in ('library.py', 'library_cache.py', 'evidence.py', 'china_price_integrity.py','china_quote_contract.py','china_vwap.py','china_complete_case.py','china_attribution.py','china_stability.py'):
        digest.update((Path(__file__).parent / name).read_bytes())
    return digest.hexdigest()


def _pick(value, keys):
    return {key: value[key] for key in keys if key in value}


def project_record(record, *, plan=False):
    """Preserve every field read by the index builder; omit numerical experiment paths."""
    if not isinstance(record, dict):
        raise ValueError('Managed research record must be a JSON object.')
    if plan:
        projected = _pick(record, ('plan_id', 'created_utc', 'holdout_first_signal', 'holdout_last_exit'))
        projected['candidate_definitions'] = {key: None for key in record['candidate_definitions']}
        return projected
    kind = record.get('kind')
    if kind == 'factor_evidence_library':
        return {'kind': kind}
    p = _pick(record, BASE_KEYS)
    if 'config' in record:
        p['config'] = _pick(record['config'], ('universe_mode',))
    if 'candidate_definitions' in record:
        p['candidate_definitions'] = {name: {key: value for key, value in spec.items() if key != 'fit_trace'}
                                      for name, spec in record['candidate_definitions'].items()}
    if kind in {'synthetic_engineering_check', 'stock_factor_research'} or ('factors' in record and 'split_date' in record):
        if 'split_date' in record:
            p['split_date'] = record['split_date']
        p['catalog_snapshot'] = {'factors': record.get('catalog_snapshot', {}).get('factors', [])}
        p['factors'] = {name: {**_pick(detail, ('flags',)), **{phase: {'metrics': detail[phase]['metrics']} for phase in ('train', 'holdout')}}
                        for name, detail in record['factors'].items()}
    elif kind == 'factor_discovery_experiment':
        p.update(_pick(record, ('selected_using_development_only', 'predeclared_reference', 'paired_improvement_mean_ci')))
        p['development'] = {name: _pick(detail, ('familywise_p', 'selection_score', 'active_periods')) for name, detail in record['development'].items()}
        p['holdout'] = {name: {'metrics': detail['metrics']} for name, detail in record['holdout'].items()}
    elif kind == 'signal_diagnostics':
        p['signals'] = {name: {'coverage_mean': detail['coverage_mean'],
            'horizon_delay_grid': [_pick(cell, ('simultaneous_grid_band', 'rank_ic_mean_ci')) for cell in detail['horizon_delay_grid']]}
            for name, detail in record['signals'].items()}
    elif kind == 'hedge_static_control_study':
        p['books'] = {name: _pick(book, ('cost_proxy_adjusted', 'paired_sharpe_difference', 'comparison_reference'))
                      for name, book in record['books'].items()}
    elif kind == 'size_momentum_hedge_study':
        p['books'] = {name: _pick(book, ('cost_proxy_adjusted', 'paired_sharpe_difference_vs_unhedged'))
                      for name, book in record['books'].items()}
    elif kind == 'size_momentum_study':
        p['books'] = {name: _pick(book, ('cost_proxy_adjusted', 'paired_sharpe_difference_vs_balanced'))
                      for name, book in record['books'].items()}
    elif kind in {'factor_mixture_study', 'momentum_crash_study', 'monthly_momentum_extension'}:
        p['books'] = {name: _pick(book, ('cost_proxy_adjusted', 'paired_sharpe_difference_vs_mom', 'paired_sharpe_difference_vs_static'))
                      for name, book in record['books'].items()}
    elif kind == 'volatility_managed_factor_study':
        p['comparisons'] = {name: _pick(detail, ('holdout_cost_proxy_adjusted', 'paired_sharpe_difference', 'max_multiplier'))
                            for name, detail in record['comparisons'].items()}
    elif kind in BOOK_KINDS:
        keys = ('metrics', 'status', 'failure', 'paired_sharpe_difference')
        p['books'] = {name: _pick(book, keys) for name, book in record['books'].items()}
        p['development'] = {'books': {name: _pick(book, keys) for name, book in record.get('development', {}).get('books', {}).items()}}
    elif kind == 'industry_seasonality_study':
        p['books'] = {name:_pick(book,('metrics','paired_sharpe_difference')) for name,book in record['books'].items()}
        p['development'] = record['development']
    elif kind in {'china_amplitude_study','china_execution_study','china_vwap_study'}:
        p.update(_pick(record,('source','summary')))
        p['data_audit']=_pick(record.get('data_audit',{}),('price_integrity','native_vwap'))
    elif kind == 'china_complete_case_study':
        p.update(_pick(record,('source','summary','protocol','quality')))
        p['data_audit']=_pick(record.get('data_audit',{}),('native_vwap',))
    elif kind == 'china_complete_case_attribution':
        p.update(_pick(record,('source','summary','protocol','quality','source_reference','parent_science_reproduced',
                              'signal_sha256','outcome_sample_sha256')))
        p['data_audit']=_pick(record.get('data_audit',{}),('native_vwap',))
    elif kind == 'china_factor_stability_audit':
        p.update(_pick(record,('source','summary','protocol','quality','source_reference','complete_source_reference',
                              'signal_sha256','outcome_sample_sha256','input_audit','data_audit','llm_calls',
                              'raw_data_retained','is_new_market_validation','limitations')))
    elif kind == 'china_price_integrity_audit':
        p.update(_pick(record,('protocol','archive','status','scope','issue_count','reason_counts')))
    elif kind == 'china_return_basis_audit':
        p.update(_pick(record,('protocol','archive','reference_archive','research_admission','convention_counts','bridge_counts')))
    elif kind == 'china_quote_contract_audit':
        p.update(_pick(record,('protocol','archive','research_admission','context_references','direction_evidence',
                              'adjustment_evidence','quote_range_evidence','normalization_reset_count')))
    elif kind == 'study_inference_sensitivity_audit':
        p.update(_pick(record, ('source_run_id', 'source_reference', 'method_summary')))
        p['protocol'] = _pick(record['protocol'], ('primary_comparison', 'primary_method'))
    elif kind in {'sharpe_interval_calibration', 'sharpe_inference_comparison'}:
        p['protocol'] = _pick(record['protocol'], ('scenarios', 'blocks', 'methods', 'trials', 'bootstrap_repeats', 'months', 'contrasts', 'statistic'))
        p['results'] = {s: {b: {'rates': _pick(value['rates'], ('null_joint_coverage', 'null_any_joint_positive', 'alternative_first_joint_positive'))}
                           for b, value in grid.items()} for s, grid in record['results'].items()}
    elif kind == 'experiment_attempt_failure':
        p.update(_pick(record, ('operation', 'error_type', 'error_summary', 'recording_mode')))
    elif kind == 'research_registry_scan':
        p['selected_entries'] = record['selected_entries']
    return p


class ProjectionReader:
    def __init__(self, store):
        store.usage_bytes()  # Reject managed symlinks before inspecting the cache.
        self.store, self.code_digest = store, _code_digest()
        self.old, self.records = {}, {}
        self.stats = {'mode': 'sha256_verified_projections', 'source_files_hashed': 0, 'source_bytes_hashed': 0,
                      'source_reports_parsed': 0, 'source_bytes_parsed': 0, 'projection_hits': 0,
                      'cache_read_bytes': 0, 'cache_load': 'absent'}
        path = store.root / CACHE_NAME
        if path.is_file():
            if path.stat().st_size > CACHE_LIMIT:
                self.stats['cache_load'] = 'oversized_ignored'
            else:
                with path.open('rb') as stream:
                    payload = stream.read(CACHE_LIMIT + 1)
                self.stats['cache_read_bytes'] = len(payload)
                try:
                    if len(payload) > CACHE_LIMIT:
                        raise ValueError('Cache grew beyond its bound.')
                    cache = json.loads(payload)
                    if (cache.get('kind') != 'library_projection_cache' or cache.get('schema_version') != 1
                            or cache.get('code_sha256') != self.code_digest or not isinstance(cache.get('records'), dict)
                            or _digest(cache['records']) != cache.get('records_sha256')):
                        raise ValueError('Cache schema/code/content mismatch.')
                    self.old = cache['records']
                    self.stats['cache_load'] = 'valid'
                except (ValueError, TypeError, AttributeError):
                    self.stats['cache_load'] = 'invalid_rebuilt'

    def __call__(self, path, maximum):
        if path.is_symlink() or path.stat().st_size > maximum:
            raise ValueError('Symlink or oversized managed record: ' + path.name)
        with path.open('rb') as stream:
            payload = stream.read(maximum + 1)
        if len(payload) > maximum:
            raise ValueError('Managed record grew beyond its size limit.')
        digest = hashlib.sha256(payload).hexdigest()
        self.stats['source_files_hashed'] += 1
        self.stats['source_bytes_hashed'] += len(payload)
        old = self.old.get(path.name)
        if isinstance(old, dict) and old.get('source_sha256') == digest and old.get('source_bytes') == len(payload) and isinstance(old.get('projection'), dict):
            self.stats['projection_hits'] += 1
            entry = old
        else:
            self.stats['source_reports_parsed'] += 1
            self.stats['source_bytes_parsed'] += len(payload)
            projected = project_record(strict_json_loads(payload), plan=path.name.startswith('plan-'))
            entry = {'source_sha256': digest, 'source_bytes': len(payload), 'projection': projected}
        self.records[path.name] = entry
        return entry['projection'], len(payload)

    def finish(self):
        if self.records == self.old and self.stats['cache_load'] == 'valid':
            write = {'status': 'unchanged', 'bytes_written': 0}
        else:
            value = {'kind': 'library_projection_cache', 'schema_version': 1, 'code_sha256': self.code_digest,
                     'records_sha256': _digest(self.records), 'records': self.records}
            text = json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
            write = self.store.replace_derived(CACHE_NAME, text, optional=True)
        self.stats.update({'cache_write': write['status'], 'cache_bytes_written': write['bytes_written'],
            'source_verification': 'Every source payload is read and hashed even on a hit; timestamp/size alone is never trusted.',
            'trace_handling': 'Full source JSON traces are decoded only on misses, then discarded from the projection. Cache is rebuildable metadata.'})
        return dict(self.stats)


def build_library_cached(store, cards):
    reader = ProjectionReader(store)
    record = build_library(store, cards, reader=reader)
    record['cache_stats'] = reader.finish()
    return record


def save_current_library(store, record):
    from .report import render_report
    page = render_report(record)
    update = store.replace_derived('library.html', page)
    return {'html': str(store.root / 'library.html'), 'view_status': update['status'],
            'view_bytes': len(page.encode()), 'storage_bytes': store.usage_bytes()}
