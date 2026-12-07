"""Registered monthly research on existing bounded input traces, without downloads."""
import hashlib
import json

import numpy as np
import pandas as pd

from .experiments import register_study_plan, record_attempt_failure
from .factor_data import FACTORS
from .factor_mixture import mixture_input_trace, mixture_specs, mixture_protocol, run_factor_mixture
from .size_momentum import pack_size_inputs, size_specs, size_protocol, run_size_momentum, size_masks
from .size_hedge import hedge_specs, hedge_protocol, run_size_hedge
from .hedge_controls import control_specs, control_protocol, run_hedge_controls
from .integrity import read_bounded_json
from .study_inputs import load_size_input_report

OPERATIONS = {'factor_mixture', 'size_momentum', 'size_hedge', 'hedge_controls'}


def scientific_spec(operation):
    from .factors import catalog
    definitions, protocol, _ = _functions(operation)
    source_ids=sorted({s for v in definitions().values() for s in v.get('source_ids',[])})
    sources={s['id']:s for s in catalog()['sources']}
    if set(source_ids)-set(sources): raise ValueError('Research contract references an unknown catalog source.')
    return {'schema_version':1, 'contract_id':'us_'+operation+'_v1',
            'data_kind':'published_monthly_portfolio_inputs_or_explicit_synthetic_fixture',
            'source_ids':source_ids,'source_references':[sources[s] for s in source_ids],
            'fidelity':'Project adaptation of cited U.S. public studies; not point-in-time stock replication.',
            'definitions':definitions(), 'protocol':protocol(),
            'quality_gate':{'missing_return_cells_allowed':0, 'forward_fill_allowed':False,
                            'post_outcome_row_filtering_allowed':False, 'minimum_evaluation_months':24},
            'input_binding':'Bounded neighboring report SHA256 and canonical monthly trace SHA256.',
            'validation_status':'research_proxy_not_promoted_to_production_alpha'}


def _functions(operation):
    mapping = {'factor_mixture':(mixture_specs,mixture_protocol,run_factor_mixture),
               'size_momentum':(size_specs,size_protocol,run_size_momentum),
               'size_hedge':(hedge_specs,hedge_protocol,run_size_hedge),
               'hedge_controls':(control_specs,control_protocol,run_hedge_controls)}
    if operation not in mapping:
        raise ValueError('Unknown registered monthly operation.')
    return mapping[operation]


def load_mixture_input(path):
    record, _ = read_bounded_json(path)
    try:
        if record.get('kind') != 'factor_mixture_study' or record['run_id'] != path.stem:
            raise ValueError('Expected a factor-mixture input report with matching identity.')
        trace = record['input_trace']
        if not isinstance(trace,dict) or set(trace) != {'months','columns','values'} or trace['columns'] != list(FACTORS):
            raise ValueError('Invalid mixture monthly trace schema.')
        if not 660 <= len(trace['months']) <= 2400 or len(trace['months']) != len(trace['values']):
            raise ValueError('Invalid bounded mixture calendar.')
        for row in trace['values']:
            if not isinstance(row,list) or len(row)!=6 or any(type(x) not in (int,float) or not np.isfinite(x) for x in row):
                raise ValueError('Mixture input values must be finite numbers, without coercion.')
        index=pd.PeriodIndex(trace['months'],freq='M')
        if list(map(str,index)) != trace['months']:
            raise ValueError('Monthly input dates must use canonical YYYY-MM strings.')
        frame=pd.DataFrame(trace['values'],index=index,columns=FACTORS)
        _, digest=mixture_input_trace(frame)
        if digest != record['derived_input_sha256'] or (record.get('data_identity') and digest != record['data_identity']['derived_input_sha256']):
            raise ValueError('Mixture input content hash mismatch.')
        coverage(frame,'factor_mixture')
    except (KeyError,TypeError,AttributeError,IndexError) as exc:
        raise ValueError('Malformed mixture input report.') from exc
    return frame,record.get('data_identity',{}),record.get('data_kind','published_factor_spreads')


def coverage(frame,operation):
    if operation not in OPERATIONS:
        raise ValueError('Unknown monthly coverage operation.')
    if operation != 'factor_mixture':
        size_masks(frame)
    index=frame.index
    if (not isinstance(index,pd.PeriodIndex) or index.freqstr!='M' or not 660 <= len(index) <= 2400
            or not index.equals(pd.period_range('1964-01',index[-1],freq='M'))
            or not np.isfinite(frame.to_numpy(dtype=float)).all()
            or (operation=='factor_mixture' and tuple(frame.columns)!=FACTORS)):
        raise ValueError('Monthly coverage requires complete ordered 1964-01 onward inputs, without filling.')
    evaluation=int((index>='2017-01').sum())
    if evaluation < 24:
        raise ValueError('Monthly evaluation requires at least 24 complete months.')
    if operation=='size_momentum':
        phases={name:int(mask.sum()) for name,mask in size_masks(frame).items()}
    elif operation=='hedge_controls':
        phases={'input_prehistory':312,'development_targets':324,'evaluation':evaluation}
    else:
        phases={'calibration':312,'bridge':324,'evaluation':evaluation}
    if sum(phases.values())!=len(index): raise ValueError('Coverage phases do not partition the monthly input.')
    return {'schema_version':2,'status':'passed','input_months':len(index),'input_columns':len(frame.columns),
            'phase_months':phases,'evaluation_months':evaluation,
            'missing_return_cells':0,'filled_cells':0,'filtered_outcome_rows':0,
            'source_first':str(index[0]),'source_last':str(index[-1]),
            'basis':'Published monthly aggregates; not a constituent or point-in-time availability audit.'}


def execute_monthly(store,step,context,input_filename, runtime):
    from . import __version__
    from .research_contracts import research_contract
    from .report import save_report
    operation=step['operation']; path=store.root/input_filename
    if operation=='factor_mixture':
        frame, original, source_kind=load_mixture_input(path); special_reference=None
        _, digest=mixture_input_trace(frame)
    else:
        frame,special_reference,original,source_kind=load_size_input_report(path)
        _, digest=pack_size_inputs(frame)
    quality=coverage(frame,operation)
    with path.open('rb') as stream:
        payload=stream.read(2*1024**2+1)
    if len(payload)>2*1024**2:
        raise ValueError('Monthly source grew beyond its read limit.')
    source_ref={'file':path.name,'bytes':len(payload),'sha256':hashlib.sha256(payload).hexdigest()}
    identity={'provider':'sha256_verified_saved_monthly_inputs','source_scope':original.get('source_scope',operation),
              'research_domain':'synthetic' if source_kind=='synthetic' else original.get('research_domain','us_equity'),
              'source_data_identity':original,'source_input_reference':source_ref,'derived_input_sha256':digest,
              'download_bytes':0,'raw_data_retained':False}
    specs, protocol, run=_functions(operation); repeats=step['parameters']['bootstrap_repeats']
    plan=register_study_plan(store,{'bootstrap_repeats':repeats,'protocol':protocol()},specs(),identity,
                             '2017-01-01',str(frame.index[-1].end_time.date()))
    try:
        record=run(frame,repeats=repeats)
        if operation in {'size_hedge','hedge_controls'}:
            record.update(input_reference=special_reference,derived_input_sha256=digest)
        if source_kind=='synthetic':
            record['data_kind']='synthetic'
        record.update(data_identity=identity,experiment_plan=plan,engine_version=__version__,runtime=runtime,
                      implementation_sha256=context['implementation_sha256'],workflow_context=context,
                      research_contract=research_contract(operation),coverage_audit=quality,is_new_market_validation=False)
        if plan['prior_overlapping_holdout_plans'] or plan['prior_related_market_holdout_plans']:
            record.setdefault('flags',[]).append('RELATED_MARKET_HISTORY_ALREADY_OBSERVED: reused saved monthly inputs')
        return save_report(store,record)
    except BaseException as exc:
        try:
            record_attempt_failure(store,plan,operation,exc,implementation_sha256=context['implementation_sha256'])
        except (ValueError,RuntimeError,OSError):
            pass
        raise
