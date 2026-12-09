"""Bounded evidence library: formulas, versions, runs and failures without market data."""

import hashlib
import json
from .integrity import strict_json_loads
import math
from collections import Counter


def validate_catalog(cards):
    sources = {source['id'] for source in cards['sources']}
    if len(sources) != len(cards['sources']):
        raise ValueError('Duplicate research source IDs.')
    nodes = {card['id']: card for card in cards['factors']}
    if len(nodes) != len(cards['factors']):
        raise ValueError('Duplicate factor IDs.')
    for name, card in nodes.items():
        if set(card['source_ids']) - sources:
            raise ValueError('Unknown source in factor ' + name)
        if card.get('parent') is not None and card['parent'] not in nodes:
            raise ValueError('Unknown parent in factor ' + name)
        if card['status'].startswith('implemented') and not card.get('formula'):
            raise ValueError('Implemented factor has no explicit formula: ' + name)
    for name in nodes:
        seen, current = set(), name
        while current is not None:
            if current in seen:
                raise ValueError('Cycle in factor lineage.')
            seen.add(current)
            current = nodes[current].get('parent')
    return nodes


def _hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _read_json(path, maximum):
    if path.is_symlink():
        raise ValueError('Managed research records must not be symlinks.')
    if path.stat().st_size > maximum:
        raise ValueError('Oversized managed record: ' + path.name)
    with path.open('rb') as stream:
        payload = stream.read(maximum + 1)
    if len(payload) > maximum:
        raise ValueError('Managed record grew beyond its size limit.')
    value = strict_json_loads(payload)
    if not isinstance(value, dict):
        raise ValueError('Managed record must be a JSON object.')
    return value, len(payload)


def _metrics(values):
    """Keep metric meaning; a zero-RF Sharpe is not silently labeled excess Sharpe."""
    allowed = ('periods', 'months', 'active_periods', 'sharpe_zero_rf', 'sharpe_excess', 'excess_sharpe',
               'annual_return', 'annualized_mean_excess_return', 'total_return', 'max_drawdown',
               'daily_close_max_drawdown', 'rank_ic_mean', 'mean_turnover', 'realized_market_beta')
    result = {}
    for key in allowed:
        value = values.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value)):
            raise ValueError('Invalid numeric metric: ' + key)
        if key in values:
            result[key] = value
    return result


def build_library(store, cards, *, reader=None):
    """Scan one bounded report at a time; omit full paths, prices, weights and curves."""
    current_cards = validate_catalog(cards)
    source_catalog={source['id']:source for source in cards['sources']}
    reader = reader or _read_json
    store.usage_bytes()  # Reject symlinks before looking at managed records.
    from .evidence import EvidenceGate
    gate = EvidenceGate(store)
    quarantined = []
    factors, runs, linked_plans = {}, {}, set()
    ignored = Counter()
    failed_attempts = []
    inference_checks = []
    inference_applications = []
    input_audits = []
    basis_audits = []
    quote_audits = []
    read_bytes, read_files, evidence_count = 0, 0, 0

    def entry(namespace, name):
        key = namespace + ':' + name
        if key not in factors:
            if len(factors) >= 1000:
                raise ValueError('Library exceeds 1000 scoped entries; use a smaller archived store.')
            factors[key] = {'key': key, 'id': name, 'namespace': namespace, 'definitions': {},
                            'source_ids': [], 'parent_keys': [], 'evidence': [], 'catalog_card_id': None,
                            'related_cards': [], 'related_entry_keys': []}
        return factors[key]

    def definition(target, value):
        value = {key: item for key, item in value.items() if key != 'fit_trace'}
        version = _hash(value)
        target['definitions'][version] = value
        sources = value.get('source_ids', []) + ([value['source_id']] if value.get('source_id') else [])
        target['source_ids'] = sorted(set(target['source_ids']) | set(sources))
        parents = value.get('features', value.get('components', []))
        if value.get('parent'):
            parents = [*parents, value['parent']]
        target['parent_keys'] = sorted(set(target['parent_keys']) | {target['namespace'] + ':' + name for name in parents})
        if target['namespace'] != 'catalog':
            relations = []
            if target['id'] in current_cards:
                relations.append((target['id'], 'same_identifier_saved_versions_remain_separate'))
            if value.get('catalog_id') in current_cards:
                relations.append((value['catalog_id'], 'signal_template_not_equivalent_stock_portfolio'))
            if target['namespace'] == 'external_lead':
                relations.extend((name, 'reviewed_project_implementation_original_scan_remains_historical')
                                 for name, card in current_cards.items() if card.get('upstream_signal_id') == target['id'])
            family = value.get('family')
            family_card = {'momentum':'momentum_12_2','reversal':'reversal_21','beta':'low_beta_252_proxy','amihud':'amihud_21'}.get(family)
            if family_card:
                relations.append((family_card, 'signal_family_template_not_equivalent_portfolio'))
            if 'estimator' in value and 'construction' in value:
                relations.append(('low_beta_252_proxy' if value['estimator'].startswith('ols') else 'beta_calendar_estimator', 'estimator_template'))
                if value['construction'] == 'bab':
                    relations.append(('bab_rank_scaled_cap2' if value.get('gross_cap') == 2 else 'bab_rank_scaled', 'portfolio_template'))
            if 'power' in value and 'factor' in value:
                card = 'volatility_managed_inverse_vol_cap2' if value['power'] == 0.5 else ('volatility_managed_cap2' if value.get('cap') == 2 else 'volatility_managed_inverse_variance')
                relations.append((card, 'overlay_template_not_new_stock_alpha'))
            for identifier, relationship in relations:
                link = {'card_id': identifier, 'relationship': relationship}
                if identifier in current_cards and link not in target['related_cards']:
                    target['related_cards'].append(link)
        return version

    def add(target, run_id, phase, outcome, **values):
        nonlocal evidence_count
        evidence_count += 1
        if evidence_count > 10000:
            raise ValueError('Library exceeds 10,000 evidence rows; use a bounded archive slice.')
        target['evidence'].append({'run_id': run_id, 'phase': phase, 'outcome': outcome, **values})

    for name, card in current_cards.items():
        target = entry('catalog', name)
        target['catalog_card_id'] = name
        target['name'] = card.get('name', name)
        definition(target, card)

    for path in sorted(store.root.glob('run-*.json')):
        record, size = reader(path, 2 * 1024**2)
        read_bytes += size; read_files += 1
        kind = record.get('kind')
        if kind == 'factor_evidence_library':
            ignored[kind] += 1
            continue
        run_id = record.get('run_id', path.stem)
        if run_id != path.stem or run_id in runs:
            raise ValueError('Run identifier conflicts with its filename or another record.')
        admitted, admission = gate.admission(path, record)
        if not admitted:
            quarantined.append({'file': path.name, 'run_id': run_id, 'reason': admission})
            continue
        synthetic = (record.get('data_kind') == 'synthetic' or kind == 'synthetic_engineering_check'
                     or record.get('provenance', '').startswith('SYNTHETIC_ONLY'))
        domain = 'synthetic' if synthetic else record.get('data_kind', record.get('config', {}).get('universe_mode', 'stock'))
        identity = record.get('data_identity', {})
        plan = record.get('experiment_plan', {})
        if plan.get('plan_id'):
            linked_plans.add(plan['plan_id'])
        flags = record.get('flags', [])
        runs[run_id] = {'kind': kind, 'file': path.name, 'html_file': path.with_suffix('.html').name if path.with_suffix('.html').is_file() else None,
                        'admission': admission,
                        'created_utc': record.get('created_utc'), 'data_kind': domain, 'synthetic': synthetic,
                        'engine_version': record.get('engine_version'), 'implementation_sha256': record.get('implementation_sha256'),
                        'data_identity_sha256': _hash(identity) if identity else None, 'experiment_plan_id': plan.get('plan_id'),
                        'daily_return_basis': (identity.get('return_representation') or {}).get('basis', 'not_recorded'),
                        'holdout_reused_locally': bool(plan.get('prior_overlapping_holdout_plans')),
                        'related_market_history_seen': bool(plan.get('prior_related_market_holdout_plans')),
                        'flags': flags}
        if kind in {'china_amplitude_study','china_execution_study'} and not synthetic:
            from .china_price_integrity import require_price_integrity
            price_check=record.get('data_audit',{}).get('price_integrity')
            source_hash=identity.get('archive',{}).get('sha256')
            try:
                if not source_hash: raise ValueError('Missing source archive identity.')
                require_price_integrity(price_check,source_hash)
                status='no_detected_conflicts'
            except ValueError:
                status='blocked' if isinstance(price_check,dict) and price_check.get('status')=='blocked' else 'unverified'
            runs[run_id]['input_integrity']={'status':status,'archive_sha256':source_hash,
                                            'universe':record['universe'],'audit_run_ids':[]}
        namespace = domain + '.signal'
        snapshot = {item['id']: item for item in record.get('catalog_snapshot', {}).get('factors', [])}
        if kind in {'synthetic_engineering_check', 'stock_factor_research'} or ('factors' in record and 'split_date' in record):
            for name, result in record['factors'].items():
                target = entry(namespace, name)
                target['catalog_card_id'] = name if name in current_cards else None
                version = definition(target, snapshot.get(name, {'id': name, 'definition_status': 'not_in_saved_snapshot'}))
                for phase in ('train', 'holdout'):
                    add(target, run_id, phase, 'synthetic_only' if synthetic else 'descriptive_only', definition_sha256=version,
                        metrics=_metrics(result[phase]['metrics']), flags=result.get('flags', []))
        elif kind == 'factor_discovery_experiment':
            for name, spec in record['candidate_definitions'].items():
                target = entry(namespace, name)
                version = definition(target, spec)
                development = record['development'][name]
                role = 'selected' if name == record['selected_using_development_only'] else ('reference' if name == record['predeclared_reference'] else 'unselected')
                add(target, run_id, 'development', 'synthetic_only' if synthetic else 'development_only', definition_sha256=version,
                    role=role, familywise_p=development['familywise_p'], selection_score=development['selection_score'],
                    active_periods=development['active_periods'])
                if name in record['holdout']:
                    selected = name == record['selected_using_development_only']
                    interval = record.get('paired_improvement_mean_ci') if selected else None
                    low = interval.get('low_95') if interval else None
                    outcome = 'exploratory_positive_interval' if low is not None and low > 0 else 'improvement_unconfirmed'
                    add(target, run_id, 'holdout', 'synthetic_only' if synthetic else outcome,
                        definition_sha256=version, role=role, metrics=_metrics(record['holdout'][name]['metrics']),
                        paired_mean_interval=interval, interval_scope='selected_vs_fixed_reference_pointwise' if selected else None)
        elif kind == 'signal_diagnostics':
            for name, detail in record['signals'].items():
                target = entry(namespace, name)
                cells = detail['horizon_delay_grid']
                corrected = [cell['simultaneous_grid_band'] for cell in cells if cell.get('simultaneous_grid_band')]
                add(target, run_id, 'development_diagnostics', 'synthetic_only' if synthetic else 'diagnostic_only',
                    coverage=detail['coverage_mean'], grid_cells=len(cells), complete_joint_cells=len(corrected),
                    positive_joint_cells=sum(band['low_95'] > 0 for band in corrected),
                    pointwise_positive_cells=sum(cell['rank_ic_mean_ci']['low_95'] is not None and cell['rank_ic_mean_ci']['low_95'] > 0 for cell in cells))
        elif kind == 'hedge_static_control_study':
            for name, detail in record['books'].items():
                target = entry('synthetic.hedge_controls' if synthetic else 'published_momentum.hedge_controls', name)
                version = definition(target, record['candidate_definitions'][name])
                band = detail['paired_sharpe_difference']
                outcome = 'descriptive_reference' if detail['comparison_reference'] is None else 'exploratory_positive_joint_interval' if band['simultaneous_low_95'] > 0 else 'improvement_unconfirmed'
                add(target, run_id, 'follow_up_on_reused_history', 'synthetic_only' if synthetic else outcome,
                    definition_sha256=version, metrics=_metrics(detail['cost_proxy_adjusted']), sharpe_difference=band,
                    comparison_reference=detail['comparison_reference'], interval_scope='joint_fifteen_control_contrasts_primary_block3_seed109' if band else None,
                    cost_basis='target_change_short_borrow_and_market_financing_proxies', flags=record['flags'])
        elif kind == 'size_momentum_hedge_study':
            for name, detail in record['books'].items():
                target = entry('synthetic.size_hedge' if synthetic else 'published_momentum.size_market_hedge', name)
                version = definition(target, record['candidate_definitions'][name])
                band = detail.get('paired_sharpe_difference_vs_unhedged')
                outcome = 'descriptive_reference' if name.endswith('.unhedged') else 'exploratory_positive_joint_interval' if band and band['simultaneous_low_95'] > 0 else 'improvement_unconfirmed'
                add(target, run_id, 'postpublication_reused_history', 'synthetic_only' if synthetic else outcome,
                    definition_sha256=version, metrics=_metrics(detail['cost_proxy_adjusted']), sharpe_difference=band,
                    interval_scope='joint_fixed_market_hedge_family' if band else None,
                    cost_basis='target_change_short_borrow_and_market_financing_proxies', flags=record['flags'])
        elif kind == 'size_momentum_study':
            for name, detail in record['books'].items():
                target = entry('synthetic.size_momentum' if synthetic else 'published_momentum.size_conditioned', name)
                version = definition(target, record['candidate_definitions'][name])
                band = detail.get('paired_sharpe_difference_vs_balanced')
                outcome = 'descriptive_reference' if name == 'vw_balanced' else 'exploratory_positive_joint_interval' if band and band['simultaneous_low_95'] > 0 else 'improvement_unconfirmed'
                add(target, run_id, 'postpublication_reused_history', 'synthetic_only' if synthetic else outcome,
                    definition_sha256=version, metrics=_metrics(detail['cost_proxy_adjusted']), sharpe_difference=band,
                    interval_scope='joint_fixed_size_and_weighting_family' if band else None,
                    cost_basis='hypothetical_constant_annual_total_cost_drag', flags=record['flags'])
        elif kind == 'factor_mixture_study':
            for name, detail in record['books'].items():
                target = entry('synthetic.mixture' if synthetic else 'published_factor.mixture', name)
                version = definition(target, record['candidate_definitions'][name])
                band = detail.get('paired_sharpe_difference_vs_mom')
                outcome = 'descriptive_reference' if name == 'mom' else 'exploratory_positive_joint_interval' if band and band['simultaneous_low_95'] > 0 else 'improvement_unconfirmed'
                add(target, run_id, 'postpublication_reused_history', 'synthetic_only' if synthetic else outcome,
                    definition_sha256=version, metrics=_metrics(detail['cost_proxy_adjusted']), sharpe_difference=band,
                    interval_scope='joint_fixed_mixture_family_vs_mom' if band else None,
                    cost_basis='factor_target_changes_and_short_exposure_proxies', flags=record['flags'])
        elif kind in {'momentum_crash_study', 'monthly_momentum_extension'}:
            extension = kind == 'monthly_momentum_extension'
            for name, detail in record['books'].items():
                namespace = 'published_momentum.monthly_risk' if extension else 'published_momentum.crash_overlay'
                target = entry('synthetic.crash_overlay' if synthetic else namespace, name)
                version = definition(target, record['candidate_definitions'][name])
                band = detail.get('paired_sharpe_difference_vs_static')
                outcome = 'descriptive_reference' if band is None else 'exploratory_positive_joint_interval' if band['simultaneous_low_95'] > 0 else 'improvement_unconfirmed'
                add(target, run_id, 'postpublication_reused_history' if extension else 'retrospective_published_sample', 'synthetic_only' if synthetic else outcome,
                    definition_sha256=version, metrics=_metrics(detail['cost_proxy_adjusted']), sharpe_difference=band,
                    interval_scope='joint_fixed_crash_overlay_family_vs_static' if band else None,
                    cost_basis='published_spread_gross_target_and_borrow_proxies', flags=record['flags'])
        elif kind == 'volatility_managed_factor_study':
            for name, detail in record['comparisons'].items():
                target = entry('synthetic.overlay' if synthetic else 'published_factor.overlay', name)
                version = definition(target, record['candidate_definitions'][name])
                band = detail['paired_sharpe_difference']
                outcome = 'exploratory_positive_joint_interval' if band['simultaneous_low_95'] > 0 else 'improvement_unconfirmed'
                add(target, run_id, 'holdout', 'synthetic_only' if synthetic else outcome,
                    definition_sha256=version, metrics=_metrics(detail['holdout_cost_proxy_adjusted']),
                    sharpe_difference=band, interval_scope='joint_predeclared_overlay_family',
                    cost_basis='target_multiplier_and_financing_proxies', max_multiplier=detail['max_multiplier'])
        elif kind in {'beta_construction_study', 'failed_beta_study', 'calendar_characteristic_study', 'momentum_path_study'}:
            suffix = '.path_book' if kind == 'momentum_path_study' else '.calendar_book' if kind == 'calendar_characteristic_study' else '.beta_book'
            portfolio_count = record.get('universe', {}).get('portfolio_count', identity.get('industry_portfolios', 12))
            universe_namespace = 'industry' if portfolio_count == 12 else 'industry' + str(portfolio_count)
            for name, detail in record['books'].items():
                target = entry(('synthetic' if synthetic else universe_namespace) + suffix, name)
                version = definition(target, record['candidate_definitions'][name])
                dev = record.get('development', {}).get('books', {}).get(name)
                if dev is not None:
                    add(target, run_id, 'development', 'synthetic_only' if synthetic else ('development_only' if dev['metrics'] else dev['status']),
                        definition_sha256=version, metrics=_metrics(dev['metrics']) if dev['metrics'] else None,
                        failure=dev.get('failure'))
                if detail['metrics'] is None:
                    add(target, run_id, 'holdout', detail['status'], definition_sha256=version, failure=detail['failure'])
                else:
                    band = detail.get('paired_sharpe_difference')
                    outcome = 'exploratory_positive_joint_interval' if band and band['simultaneous_low_95'] > 0 else 'improvement_unconfirmed'
                    if name == record.get('reference'):
                        outcome = 'descriptive_reference'
                    add(target, run_id, 'holdout', 'synthetic_only' if synthetic else outcome, definition_sha256=version, metrics=_metrics(detail['metrics']),
                        sharpe_difference=band, interval_scope='complete_surviving_books_only' if band else None,
                        cost_basis='daily_funded_research_book_no_constituent_costs')
        elif kind == 'industry_seasonality_study':
            for name, detail in record['books'].items():
                target = entry('synthetic.seasonality' if synthetic else 'industry49.seasonality', name)
                version = definition(target,record['candidate_definitions'][name])
                add(target,run_id,'development','synthetic_only' if synthetic else 'development_only',
                    definition_sha256=version,metrics=_metrics(record['development'][name]))
                band=detail.get('paired_sharpe_difference')
                outcome=('descriptive_reference' if name==record['reference'] else
                         'exploratory_positive_joint_interval' if band and band['simultaneous_low_95']>0 else 'improvement_unconfirmed')
                add(target,run_id,'postpublication_reused_history','synthetic_only' if synthetic else outcome,
                    definition_sha256=version,metrics=_metrics(detail['metrics']),sharpe_difference=band,
                    interval_scope='joint_ten_contrast_studentized_b12_l6' if band else None,
                    cost_basis='monthly_funded_drift_aware_industry_proxy_no_constituent_costs')
        elif kind == 'china_quote_contract_audit':
            from .china_quote_contract import validate_quote_summary
            validate_quote_summary(record)
            quote_audits.append({'run_id':run_id,'archive_sha256':record['archive']['sha256'],'universe':record['universe'],
                                 'research_admission':'not_granted','context_references':record['context_references'],
                                 'direction_evidence':record['direction_evidence'],'adjustment_evidence':record['adjustment_evidence'],
                                 'quote_range_evidence':record['quote_range_evidence']})
        elif kind == 'china_return_basis_audit':
            source_hash=record.get('archive',{}).get('sha256')
            reference_hash=record.get('reference_archive',{}).get('sha256')
            if (record.get('protocol')!='cn_return_basis_diagnostic_v1' or record.get('research_admission')!='not_granted'
                    or record.get('universe') not in {'csi300','csi500'}
                    or any(not isinstance(s,str) or len(s)!=64 or any(c not in '0123456789abcdef' for c in s)
                           for s in (source_hash,reference_hash))):
                raise ValueError('Invalid saved return basis diagnostic.')
            for key in ('convention_counts','bridge_counts'):
                counts=record.get(key)
                if (not isinstance(counts,dict) or any(type(n) is not int or n<0 for n in counts.values())
                        or sum(counts.values())>20000000):
                    raise ValueError('Invalid bounded return basis counts.')
            if set(record['convention_counts'])!={'both_conventions_match','adjusted_only','raw_only','neither_matches','unclassified_transitions'}:
                raise ValueError('Incomplete return basis classification counts.')
            basis_audits.append({'run_id':run_id,'archive_sha256':source_hash,'reference_archive_sha256':reference_hash,
                                 'universe':record['universe'],'research_admission':'not_granted',
                                 'convention_counts':record['convention_counts'],'bridge_counts':record['bridge_counts']})
        elif kind == 'china_price_integrity_audit':
            from .china_price_integrity import PROTOCOL
            source_hash=record.get('archive',{}).get('sha256')
            if (record.get('protocol')!=PROTOCOL or record.get('status') not in {'blocked','no_detected_conflicts'}
                    or not isinstance(source_hash,str) or len(source_hash)!=64 or any(c not in '0123456789abcdef' for c in source_hash)
                    or record.get('universe') not in {'csi300','csi500'}):
                raise ValueError('Invalid saved Chinese price integrity audit.')
            input_audits.append({'run_id':run_id,'archive_sha256':source_hash,'universe':record['universe'],
                                 'status':record['status'],'scope':record['scope'],'issue_count':record['issue_count'],
                                 'reason_counts':record['reason_counts']})
        elif kind == 'china_execution_study':
            source_catalog[record['source']['id']]=record['source']
            synthetic=record.get('data_kind')=='synthetic' or record.get('data_identity',{}).get('research_domain')=='synthetic'
            for name,spec in record['candidate_definitions'].items():
                target=entry(('synthetic.' if synthetic else '')+'cn.'+record['universe']+'.amplitude.execution',name)
                version=definition(target,spec)
                for phase in ('development','historical_evaluation','post_publication'):
                    for cost,group in record['summary'][phase].items():
                        s=group[name]
                        add(target,run_id,phase,'synthetic_only' if synthetic else 'conditional_execution_unconfirmed',
                            definition_sha256=version,cost_bps=int(cost),metrics=_metrics(s['returns']),
                            observed_months=s['returns']['observed_periods'],missing_months=s['returns']['missing_periods'],
                            observed_mean=s['returns']['mean'],long_excess_mean=s['excess_vs_same_cost_reference']['mean'],
                            execution_scope='conditional_restriction_timing_unverified',is_new_market_validation=False)
        elif kind == 'china_factor_stability_audit':
            from .china_stability import verify_bound_result,METRICS
            verify_bound_result(record,store.root)
            source_catalog[record['source']['id']]=record['source']
            synthetic=record.get('data_kind')=='synthetic' or identity.get('research_domain')=='synthetic'
            for phase in ('development','historical_evaluation','post_publication'):
                for pair in record['summary'][phase]:
                    name,reference=pair['candidates']
                    target=entry(('synthetic.' if synthetic else '')+'cn.'+record['universe']+'.vwap_complete_case',name)
                    version=definition(target,record['candidate_definitions'][name])
                    add(target,run_id,phase,'synthetic_only' if synthetic else 'diagnostic_only',definition_sha256=version,
                        comparison_reference=reference,joint_months=pair['joint_months'],missing_months=pair['missing_months'],
                        difference_means={k:pair['metrics'][k]['mean'] for k in METRICS},
                        model_mean_direction_conflict=pair['model_mean_direction_conflict'],
                        execution_scope='retrospective_omission_sensitivity_not_new_validation',is_new_market_validation=False)
        elif kind == 'china_complete_case_attribution':
            from .china_attribution import validate_summary,read_parent,MODELS
            validate_summary(record)
            parent,_=read_parent(store.root/record['source_reference']['file'],record['source_reference'])
            if any(record.get(key)!=parent.get(key) for key in ('universe','candidate_definitions','source','data_identity','signal_sha256','outcome_sample_sha256')):
                raise ValueError('Attribution identity differs from parent study.')
            source_catalog[record['source']['id']]=record['source']
            synthetic=record.get('data_kind')=='synthetic' or identity.get('research_domain')=='synthetic'
            for name,spec in record['candidate_definitions'].items():
                target=entry(('synthetic.' if synthetic else '')+'cn.'+record['universe']+'.vwap_complete_case',name)
                version=definition(target,spec)
                for phase in ('development','historical_evaluation','post_publication'):
                    for model in MODELS:
                        s=record['summary'][phase][model][name]
                        add(target,run_id,phase,'synthetic_only' if synthetic else 'diagnostic_only',definition_sha256=version,
                            model=model,source_run_id=record['source_reference']['run_id'],
                            partial_rank_ic_mean=s['partial_rank_ic']['mean'],residual_spread_mean=s['residual_spread']['mean'],
                            observed_months=s['raw_spread']['observed_periods'],missing_months=s['raw_spread']['missing_periods'],
                            execution_scope='same_period_descriptive_association_not_causal_alpha',is_new_market_validation=False)
        elif kind == 'china_complete_case_study':
            from .china_complete_case import validate_complete_summary
            validate_complete_summary(record)
            source_catalog[record['source']['id']]=record['source']
            synthetic=record.get('data_kind')=='synthetic' or identity.get('research_domain')=='synthetic'
            for name,spec in record['candidate_definitions'].items():
                target=entry(('synthetic.' if synthetic else '')+'cn.'+record['universe']+'.vwap_complete_case',name)
                version=definition(target,spec)
                for phase in ('development','historical_evaluation','post_publication'):
                    s=record['summary'][phase][name]
                    add(target,run_id,phase,'synthetic_only' if synthetic else 'historical_proxy_unconfirmed',definition_sha256=version,
                        metrics={'periods':s['rank_ic']['periods'],'rank_ic_mean':s['rank_ic']['mean']},
                        conditional_spread_mean=s['complete_case_spread']['mean'],
                        observed_months=s['rank_ic']['observed_periods'],missing_months=s['rank_ic']['missing_periods'],
                        outcome_fraction=record['quality']['outcome_fraction'],
                        execution_scope='retrospective_complete_cases_not_a_portfolio',is_new_market_validation=False)
        elif kind in {'china_amplitude_study','china_vwap_study'}:
            if kind=='china_vwap_study':
                from .china_vwap import validate_native_summary
                validate_native_summary(identity,record.get('data_audit'))
            source_catalog[record['source']['id']]=record['source']
            synthetic=record.get('data_kind')=='synthetic' or record.get('data_identity',{}).get('research_domain')=='synthetic'
            for name,spec in record['candidate_definitions'].items():
                suffix='.vwap_amplitude' if kind=='china_vwap_study' else '.amplitude'
                target=entry(('synthetic.' if synthetic else '')+'cn.'+record['universe']+suffix,name)
                version=definition(target,spec)
                for phase in ('development','historical_evaluation','post_publication'):
                    s=record['summary'][phase][name]
                    add(target,run_id,phase,'synthetic_only' if synthetic else 'historical_proxy_unconfirmed',definition_sha256=version,
                        metrics={'periods':s['rank_ic']['periods'],'rank_ic_mean':s['rank_ic']['mean']},
                        long_excess_mean=s['long_excess']['mean'],missing_months=s['rank_ic']['missing_periods'],
                        execution_scope='native_vwap_research_assumption_unfilled' if kind=='china_vwap_study' else 'theoretical_prices_unfilled_trading_restrictions',is_new_market_validation=False)
        elif kind == 'study_inference_sensitivity_audit':
            inference_applications.append({'run_id': run_id, 'source_run_id': record['source_run_id'],
                'source_reference': record['source_reference'], 'primary_comparison': record['protocol']['primary_comparison'],
                'primary_method': record['protocol']['primary_method'], 'method_summary': record['method_summary'],
                'role': 'Post-result inference sensitivity only; source returns and factor evidence labels are unchanged.'})
        elif kind in {'sharpe_interval_calibration', 'sharpe_inference_comparison'}:
            protocol = record['protocol']
            if type(protocol['trials']) is not int or not 10 <= protocol['trials'] <= 200:
                raise ValueError('Invalid saved simulation trial bound.')
            cells = []
            labels = list(protocol['methods']) if kind == 'sharpe_inference_comparison' else [str(b) for b in protocol['blocks']]
            for scenario in protocol['scenarios']:
                for label in labels:
                    detail = record['results'][scenario][label]
                    rates = {name: detail['rates'][name] for name in ('null_joint_coverage', 'null_any_joint_positive', 'alternative_first_joint_positive')}
                    for rate in rates.values():
                        if type(rate['count']) is not int or type(rate['trials']) is not int or not 0 <= rate['count'] <= rate['trials'] or rate['trials'] != protocol['trials']:
                            raise ValueError('Invalid saved simulation count.')
                        if (isinstance(rate['rate'], bool) or not isinstance(rate['rate'], (int, float)) or not math.isfinite(rate['rate'])
                            or not math.isclose(rate['rate'], rate['count']/rate['trials'], rel_tol=0, abs_tol=1e-12)):
                            raise ValueError('Invalid saved simulation rate.')
                        interval = rate['wilson_95']
                        if (not isinstance(interval, list) or len(interval) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in interval)
                            or not 0 <= interval[0] <= interval[1] <= 1
                            or not interval[0]-1e-12 <= rate['rate'] <= interval[1]+1e-12):
                            raise ValueError('Invalid saved simulation rate interval.')
                    cell = {'scenario': scenario, 'block_months': protocol['methods'][label]['block_length'] if 'methods' in protocol else int(label), 'rates': rates}
                    if 'methods' in protocol:
                        cell.update({'method': label, 'hac_lags': protocol['methods'][label]['hac_lags']})
                    cells.append(cell)
            inference_checks.append({'run_id': run_id, 'data_kind': 'synthetic',
                'design': {k: protocol[k] for k in ('trials', 'bootstrap_repeats', 'months', 'contrasts', 'statistic')},
                'coverage_grid': cells, 'role': 'Inference-method diagnostic; no new market evidence or automatic change to saved outcome labels.'})
        elif kind == 'experiment_attempt_failure':
            failed_attempts.append({'run_id': run_id, 'file': path.name, 'plan_id': plan.get('plan_id'),
                                    'operation': record['operation'], 'error_type': record['error_type'],
                                    'error_summary': record['error_summary'], 'recording_mode': record['recording_mode']})
        elif kind == 'research_registry_scan':
            for lead in record['selected_entries']:
                target = entry('external_lead', lead['id'])
                version = definition(target, lead)
                target['name'] = lead['name']
                add(target, run_id, 'source_review', 'unreviewed_research_lead', definition_sha256=version)
        else:
            ignored[kind or 'unknown'] += 1

    for audit in inference_applications:
        if audit['source_run_id'] in runs:
            runs[audit['source_run_id']].setdefault('inference_audit_run_ids', []).append(audit['run_id'])
    for run in runs.values():
        check=run.get('input_integrity')
        if check is None: continue
        for audit in input_audits:
            if (audit['archive_sha256']==check['archive_sha256'] and audit['universe']==check['universe']
                    and audit['status']=='blocked'):
                check['status']='blocked'
                check['audit_run_ids'].append(audit['run_id'])
        # A later passing audit never certifies a historical computation retroactively.
        check['basis_audit_run_ids']=[a['run_id'] for a in basis_audits
            if a['archive_sha256']==check['archive_sha256'] and a['universe']==check['universe']]
        check['related_quote_audit_run_ids']=[a['run_id'] for a in quote_audits
            if a['archive_sha256']==check['archive_sha256'] and a['universe']==check['universe']]
    for target in factors.values():
        for evidence in target['evidence']:
            check=runs[evidence['run_id']].get('input_integrity')
            if check is not None and check['status']!='no_detected_conflicts':
                evidence['archived_outcome']=evidence['outcome']
                evidence['outcome']='input_integrity_'+check['status']
                evidence['archived_metrics']={k:evidence.pop(k) for k in
                    ('metrics','observed_mean','long_excess_mean') if k in evidence}
                evidence['is_new_market_validation']=False
                evidence['comparison_allowed']=False
    unresolved = []
    for path in sorted(store.root.glob('plan-*.json')):
        plan, size = reader(path, 128 * 1024)
        read_bytes += size; read_files += 1
        if plan['plan_id'] not in linked_plans:
            unresolved.append({'plan_id': plan['plan_id'], 'file': path.name, 'created_utc': plan.get('created_utc'),
                               'candidate_count': len(plan['candidate_definitions']),
                               'holdout_first': plan['holdout_first_signal'], 'holdout_last': plan['holdout_last_exit'],
                               'status': 'no_linked_result_unknown_completion'})
    ordered = [factors[key] for key in sorted(factors)]
    for target in ordered:
        for relation in target['related_cards']:
            parent = factors['catalog:' + relation['card_id']]
            if target['key'] not in parent['related_entry_keys']:
                parent['related_entry_keys'].append(target['key'])
    for target in ordered:
        outcomes = Counter(item['outcome'] for item in target['evidence'])
        target['outcome_counts'] = dict(sorted(outcomes.items()))
        target['run_count'] = len({item['run_id'] for item in target['evidence']})
        target['promotion_status'] = 'not_automatically_validated'
    return {'kind': 'factor_evidence_library', 'entries': ordered, 'runs': runs, 'unresolved_plans': unresolved,
            'quarantined_reports': quarantined, 'evidence_admission': gate.summary(),
            'failed_attempts': failed_attempts, 'inference_checks': inference_checks, 'inference_applications': inference_applications,
            'input_integrity_audits':input_audits,
            'return_basis_audits':basis_audits,
            'quote_contract_audits':quote_audits,
            'source_catalog': list(source_catalog.values()), 'entry_count': len(ordered), 'evidence_count': evidence_count,
            'namespace_counts': dict(sorted(Counter(item['namespace'] for item in ordered).items())),
            'outcome_counts': dict(sorted(Counter(e['outcome'] for item in ordered for e in item['evidence']).items())),
            'read_stats': {'files': read_files, 'bytes': read_bytes, 'maximum_record_bytes': 2 * 1024**2,
                           'scope': 'Report and plan JSON only; workflow receipt/input/output verification performs additional reads.',
                           'full_price_or_factor_matrices_loaded': False},
            'ignored_non_factor_kinds': dict(sorted(ignored.items())),
            'limitations': ['Catalog metadata, external research leads, synthetic checks and real historical experiments stay in separate namespaces.',
                            'The same signal ID in a stock and an industry experiment is not assumed to be the same investable factor.',
                            'Definitions are versioned from saved snapshots; current catalog text never overwrites past evidence. Historical reports without definitions remain explicitly unresolved.',
                            'No outcome automatically validates, ranks for deployment or deletes a factor. Positive intervals remain exploratory, including when history is reused.',
                            'A plan without a linked result can be interrupted, failed or unfinished; this index does not invent its outcome.',
                            'Reads one small JSON report at a time and omits full derived paths/weights from this index. It does not contact the network or call a model.']}
