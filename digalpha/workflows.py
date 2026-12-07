"""Strict local workflows with immutable events and hash-verified resume.

Only explicit built-in operations run. A completed step is reusable; an interrupted
step may execute again. Report bundles are not an exactly-once transaction, so an
uncommitted report may remain after a crash and must not be silently promoted.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import time
import tomllib
from uuid import uuid4

import numpy as np
import pandas as pd

from . import __version__
from .experiments import record_attempt_failure, register_study_plan
from .factor_data import ROOT
from .performance import implementation_digest
from .report import save_report, workflow_publication
from .replay import replay_report
from .seasonality_data import FACTOR_COLUMNS, URL, fetch_seasonality_inputs
from .seasonality_study import pack_inputs, run_seasonality_study, seasonality_protocol, seasonality_specs
from .storage import BoundedStore
from .operation_registry import operation_registry, operation_spec

MAX_CONFIG = MAX_EVENT = 64 * 1024
MAX_REPORT = 2 * 1024**2
EVENT_RESERVE = 128 * 1024
MAX_EVENTS = 512
JOB = re.compile(r'[0-9a-f]{16}')
STEP = re.compile(r'[a-z][a-z0-9_]{0,47}')
RUN = re.compile(r'run-\d{8}T\d{6}Z-[0-9a-f]{8}\.(json|html)')
OPERATIONS = frozenset(operation_registry())
SOURCE_URLS = frozenset((URL, ROOT+'F-F_Research_Data_Factors_CSV.zip', ROOT+'F-F_Momentum_Factor_CSV.zip'))
# An already-loaded process must not label old in-memory functions with the
# fingerprint of edited source files when starting its next job.
_LOADED_IMPLEMENTATION = implementation_digest()


def _dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _hash(value):
    return hashlib.sha256(_dump(value).encode()).hexdigest()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate workflow JSON field.')
        result[key] = value
    return result


def _number(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError('Nonfinite workflow JSON number.')
    return result


def _json(payload):
    def reject(_):
        raise ValueError('Nonfinite workflow JSON constant.')
    try:
        return json.loads(payload, object_pairs_hook=_unique, parse_float=_number, parse_constant=reject)
    except (UnicodeDecodeError, RecursionError) as exc:
        raise ValueError('Workflow JSON must use UTF-8 and bounded nesting.') from exc


def _bytes(path, maximum):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > maximum:
        raise ValueError('Expected an ordinary bounded workflow input or artifact.')
    with path.open('rb') as stream:
        data = stream.read(maximum+1)
    if len(data) > maximum:
        raise ValueError('Workflow input or artifact grew beyond its limit.')
    return data


def _normalized(raw):
    if not isinstance(raw, dict) or set(raw)-{'schema_version','name','allow_network','steps','research_review'}:
        raise ValueError('Unknown workflow configuration field.')
    if type(raw.get('schema_version')) is not int or raw['schema_version'] != 1:
        raise ValueError('Workflow schema_version must be integer 1.')
    name = raw.get('name')
    if not isinstance(name, str) or not 1 <= len(name) <= 80 or not name.isprintable():
        raise ValueError('Workflow name must contain 1..80 printable characters.')
    network = raw.get('allow_network', False)
    if type(network) is not bool:
        raise ValueError('allow_network must be a boolean.')
    steps = raw.get('steps')
    if not isinstance(steps, list) or not 1 <= len(steps) <= 16:
        raise ValueError('Use 1..16 workflow steps.')
    result, seen = [], set()
    for value in steps:
        if not isinstance(value, dict) or set(value)-{'id','operation','parameters','input_step','input_file'}:
            raise ValueError('Unknown workflow step field.')
        identifier, operation = value.get('id'), value.get('operation')
        if not isinstance(identifier, str) or not STEP.fullmatch(identifier) or identifier in seen:
            raise ValueError('Step identifiers must be unique simple lowercase identifiers.')
        if not isinstance(operation, str) or operation not in OPERATIONS:
            raise ValueError('Workflow operation is not allowlisted.')
        parameters = value.get('parameters', {})
        descriptor=operation_spec(operation)
        allowed = set(descriptor['parameters'])
        if not isinstance(parameters, dict) or set(parameters)-allowed:
            raise ValueError('Unknown workflow operation parameter.')
        step = {'id': identifier, 'operation': operation, 'parameters': {}}
        if descriptor['input']:
            if ('input_step' in value) == ('input_file' in value):
                raise ValueError('This operation requires exactly one input_step or input_file.')
            if 'input_step' in value:
                prior = value['input_step']
                if not isinstance(prior, str) or prior not in seen:
                    raise ValueError('input_step must refer to an earlier step; cycles and forward references are forbidden.')
                upstream=operation_spec(next(s['operation'] for s in result if s['id']==prior))
                if upstream['output_kind']=='verification_summary':
                    raise ValueError('A verification step consumes a study report, not another verification summary.')
                if descriptor.get('input_kind') and descriptor['input_kind']!=upstream['output_kind']:
                    raise ValueError('Workflow dependency has an incompatible input report kind.')
                step['input_step'] = prior
            else:
                filename = value['input_file']
                if not isinstance(filename, str) or not RUN.fullmatch(filename) or not filename.endswith('.json'):
                    raise ValueError('input_file must be a plain neighboring run JSON filename.')
                step['input_file'] = filename
        else:
            if 'input_step' in value or 'input_file' in value:
                raise ValueError('This operation accepts no report input.')
        if operation!='verify_study':
            repeats = parameters.get('bootstrap_repeats', descriptor['default_repeats'])
            seasonality_protocol(repeats)
            step['parameters']['bootstrap_repeats'] = repeats
            if operation == 'synthetic_seasonality':
                seed = parameters.get('seed', 781)
                if type(seed) is not int or not 0 <= seed < 2**32:
                    raise ValueError('Synthetic seed must be an integer in 0..2^32-1.')
                step['parameters']['seed'] = seed
            elif descriptor['network'] and not network:
                raise ValueError('seasonality_study requires explicit allow_network=true.')
        result.append(step); seen.add(identifier)
    config={'schema_version':1, 'name':name, 'allow_network':network, 'steps':result}
    if 'research_review' in raw:
        from .research_reviews import NAME
        review=raw['research_review']
        if not isinstance(review,str) or not NAME.fullmatch(review) or network:
            raise ValueError('Reviewed workflows require a plain review filename and allow_network=false.')
        config['research_review']=review
    return config


def validate_workflow(path):
    """Read and validate a bounded TOML configuration without any side effects."""
    try:
        return _normalized(tomllib.loads(_bytes(Path(path), MAX_CONFIG).decode('utf-8')))
    except (UnicodeDecodeError, RecursionError) as exc:
        raise ValueError('Workflow TOML must use UTF-8 and bounded nesting.') from exc


def _reference(store, filename):
    if not isinstance(filename, str) or not RUN.fullmatch(filename):
        raise ValueError('Workflow artifact must use a plain run filename.')
    payload = _bytes(store.root/filename, MAX_REPORT)
    return {'file':filename, 'bytes':len(payload), 'sha256':hashlib.sha256(payload).hexdigest()}


def _check_references(store, refs, *, verified=None):
    _reference_shapes(refs)
    for ref in refs:
        if verified is not None and ref['file'] in verified:
            if verified[ref['file']]!=ref:
                raise ValueError('Conflicting workflow references for the same immutable artifact.')
            continue
        if _reference(store, ref['file']) != ref:
            raise ValueError('Workflow artifact content or identity changed.')
        if verified is not None:
            verified[ref['file']]=ref


def _reference_shapes(refs, *, allow_empty=False):
    if not isinstance(refs, list) or not (0 if allow_empty else 1) <= len(refs) <= 32:
        raise ValueError('Invalid bounded workflow artifact references.')
    seen = set()
    for ref in refs:
        if (not isinstance(ref, dict) or set(ref) != {'file','bytes','sha256'}
                or not isinstance(ref['file'], str) or not RUN.fullmatch(ref['file'])
                or type(ref['bytes']) is not int or not 0 < ref['bytes'] <= MAX_REPORT
                or not isinstance(ref['sha256'], str) or not re.fullmatch('[0-9a-f]{64}',ref['sha256'])
                or ref['file'] in seen):
            raise ValueError('Workflow artifact content or identity changed.')
        seen.add(ref['file'])


def _input_references(store, filename):
    """Bind a report and bounded transitive neighboring-report references."""
    from .evidence import EvidenceGate
    gate=EvidenceGate(store)
    queue, result = [filename], {}
    while queue:
        current = queue.pop()
        if current in result:
            continue
        if len(result) >= 32:
            raise ValueError('Workflow input reference closure exceeds 32 reports.')
        result[current] = _reference(store,current)
        record = _json(_bytes(store.root/current, MAX_REPORT))
        if not isinstance(record, dict) or record.get('run_id') != Path(current).stem:
            raise ValueError('Workflow input report identity mismatch.')
        admitted,reason=gate.admission(store.root/current,record)
        if not admitted:
            raise ValueError('Workflow input is not admitted: '+reason)
        pending = [record]
        while pending:
            value = pending.pop()
            if isinstance(value, dict):
                if {'file','bytes','sha256'} <= set(value) and isinstance(value['file'],str) and RUN.fullmatch(value['file']):
                    ref = {key:value[key] for key in ('file','bytes','sha256')}
                    _check_references(store,[ref])
                    if ref['file'].endswith('.json'):
                        queue.append(ref['file'])
                elif {'source_report_file','source_report_sha256'} <= set(value):
                    ref = _reference(store,value['source_report_file'])
                    if ref['sha256'] != value['source_report_sha256'] or ('source_report_bytes' in value and ref['bytes'] != value['source_report_bytes']):
                        raise ValueError('Transitive workflow input content changed.')
                    queue.append(ref['file'])
                pending.extend(value.values())
            elif isinstance(value, list):
                pending.extend(x for x in value if isinstance(x,(dict,list)))
    return [result[name] for name in sorted(result)]


def _runtime():
    return {'python':platform.python_version(), 'numpy':np.__version__, 'pandas':pd.__version__, 'engine_version':__version__}


def _catalog_hash():
    return hashlib.sha256(_bytes(Path(__file__).with_name('catalog.json'), MAX_REPORT)).hexdigest()


def _job_id(job_id):
    if not isinstance(job_id,str) or not JOB.fullmatch(job_id):
        raise ValueError('Workflow job ID must be 16 lowercase hexadecimal characters.')
    return job_id


@contextmanager
def _lease(store, job_id, *, create=True):
    """Kernel lease survives neither close nor process death; the byte file remains."""
    path = store.root/('workflow-'+_job_id(job_id)+'.lease')
    if create:
        with store.lock():
            if not path.exists():
                if store.usage_bytes()+1 > store.max_bytes:
                    raise ValueError('Storage budget cannot create the workflow lease.')
                with path.open('xb') as stream:
                    stream.write(b'0'); stream.flush(); os.fsync(stream.fileno())
    if path.is_symlink() or not path.is_file() or path.stat().st_size != 1:
        raise ValueError('Invalid or missing workflow kernel lease file.')
    with path.open('r+b') as stream:
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise RuntimeError('Workflow is running in another process: '+job_id) from None
            raise
        try:
            yield stream
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _events(store, job_id):
    prefix = 'workflow-'+_job_id(job_id)+'-'
    paths = sorted(store.root.glob(prefix+'*.json'))
    if not paths or len(paths) > MAX_EVENTS:
        raise ValueError('Workflow event log is missing or exceeds its bound.')
    result, previous = [], None
    for sequence,path in enumerate(paths):
        if path.name != prefix+f'{sequence:04d}.json':
            raise ValueError('Workflow event sequence contains a gap or invalid filename.')
        payload = _bytes(path,MAX_EVENT)
        value = _json(payload)
        keys = {'kind','schema_version','job_id','sequence','created_utc','previous_sha256','event','payload'}
        if (not isinstance(value,dict) or set(value)!=keys or value['kind']!='workflow_event'
                or type(value['schema_version']) is not int or value['schema_version']!=1
                or value['job_id']!=job_id or type(value['sequence']) is not int or value['sequence']!=sequence
                or value['previous_sha256']!=previous or not isinstance(value['payload'],dict)
                or not isinstance(value['event'], str) or not isinstance(value['created_utc'], str)):
            raise ValueError('Workflow event schema or hash chain mismatch.')
        try:
            stamp = datetime.fromisoformat(value['created_utc'])
            if stamp.tzinfo is None or stamp.utcoffset().total_seconds() != 0:
                raise ValueError('Expected UTC event timestamp.')
        except (ValueError, OverflowError) as exc:
            raise ValueError('Invalid UTC workflow event timestamp.') from exc
        result.append(value); previous = hashlib.sha256(payload).hexdigest()
    return result,previous


def _append(store, job_id, events, previous, event, payload):
    sequence = len(events)
    if sequence >= MAX_EVENTS:
        raise ValueError('Workflow event limit reached; keep the existing log for audit.')
    value = {'kind':'workflow_event','schema_version':1,'job_id':job_id,'sequence':sequence,
             'created_utc':datetime.now(timezone.utc).isoformat(),'previous_sha256':previous,'event':event,'payload':payload}
    document = _dump(value)
    if len(document.encode()) > MAX_EVENT:
        raise ValueError('Workflow event exceeds 64 KiB.')
    store.write_bundle({f'workflow-{job_id}-{sequence:04d}.json':document})
    events.append(value)
    return hashlib.sha256(document.encode()).hexdigest()


def _state(events):
    if events[0]['event']!='planned':
        raise ValueError('Workflow must begin with a plan.')
    planned=events[0]['payload']
    if set(planned)!={'config','config_sha256','implementation_sha256','runtime','catalog_sha256','research_contracts','external_inputs'}:
        raise ValueError('Workflow planned payload schema mismatch.')
    config=_normalized(planned['config'])
    if planned['config']!=config or planned['config_sha256']!=_hash(config):
        raise ValueError('Workflow plan configuration hash mismatch.')
    for field in ('implementation_sha256', 'catalog_sha256'):
        if not isinstance(planned[field], str) or not re.fullmatch('[0-9a-f]{64}', planned[field]):
            raise ValueError('Invalid workflow identity hash.')
    runtime = planned['runtime']
    if (not isinstance(runtime, dict) or set(runtime) != {'python','numpy','pandas','engine_version'}
            or any(not isinstance(v,str) or not 1 <= len(v) <= 80 for v in runtime.values())):
        raise ValueError('Invalid workflow runtime identity.')
    contracts = planned['research_contracts']
    if (not isinstance(contracts,dict) or set(contracts) != {'by_step','definitions'}
            or not isinstance(contracts['by_step'],dict) or not isinstance(contracts['definitions'],dict)
            or set(contracts['by_step']) != {s['id'] for s in config['steps'] if s['operation'] != 'verify_study'}
            or any(not isinstance(v,str) for v in contracts['by_step'].values())
            or set(contracts['definitions']) != set(contracts['by_step'].values())):
        raise ValueError('Invalid workflow research contract mapping.')
    for digest, spec in contracts['definitions'].items():
        if (not isinstance(spec,dict) or digest != hashlib.sha256(json.dumps(
                spec,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()):
            raise ValueError('Workflow research contract content hash mismatch.')
    external = planned['external_inputs']
    if not isinstance(external,dict) or set(external) != {s['id'] for s in config['steps'] if 'input_file' in s}:
        raise ValueError('Invalid workflow external input mapping.')
    for step in config['steps']:
        if 'input_file' in step:
            _reference_shapes(external[step['id']])
            if step['input_file'] not in {r['file'] for r in external[step['id']]}:
                raise ValueError('Workflow external input closure omits its root report.')
    steps=config['steps']; completed={}; attempts={}; active=None; last='planned'
    for event in events[1:]:
        kind,p=event['event'],event['payload']
        fields={'step_started':{'step_id','attempt','input_references'},
                'step_succeeded':{'step_id','attempt','input_references','artifacts','duration_seconds'},
                'failed':{'step_id','error_type','error_summary','uncommitted_artifacts'},
                'interrupted':{'step_id','error_type','error_summary','uncommitted_artifacts'},
                'cancelled':{'step_id','error_type','error_summary','uncommitted_artifacts'},
                'resumed':{'completed_steps','warning'},'completed':{'completed_steps'}}
        if kind not in fields or set(p)!=fields[kind]:
            raise ValueError('Workflow event payload schema mismatch.')
        if last in {'completed','cancelled'}:
            raise ValueError('A completed workflow has unexpected later events.')
        if last in {'failed','interrupted'} and kind!='resumed':
            raise ValueError('Failed workflow requires an explicit resume event.')
        if kind=='step_started':
            index=len(completed)
            if active is not None or index>=len(steps) or p.get('step_id')!=steps[index]['id']:
                raise ValueError('Invalid workflow step transition.')
            identifier=p['step_id']; attempt=attempts.get(identifier,0)+1
            if type(p.get('attempt')) is not int or p['attempt']!=attempt:
                raise ValueError('Invalid workflow attempt sequence.')
            _reference_shapes(p['input_references'], allow_empty=True)
            step = steps[index]
            if 'input_file' in step and p['input_references'] != external[identifier]:
                raise ValueError('Started step changed its planned external input closure.')
            if 'input_step' in step and completed[step['input_step']]['artifacts'][0] not in p['input_references']:
                raise ValueError('Started step omits its dependency output.')
            attempts[identifier]=attempt; active=p
        elif kind=='step_succeeded':
            if (active is None or p.get('step_id')!=active['step_id'] or p.get('attempt')!=active['attempt']
                    or type(p.get('attempt')) is not int
                    or type(p['duration_seconds']) not in (int,float) or not math.isfinite(p['duration_seconds'])
                    or p['duration_seconds'] < 0 or p.get('input_references')!=active['input_references']):
                raise ValueError('Step commit does not match its started attempt.')
            completed[p['step_id']]=p; active=None
        elif kind in {'failed','interrupted','cancelled'}:
            if p.get('step_id') != (active['step_id'] if active else None):
                raise ValueError('Workflow failure refers to a different active step.')
            active=None
        elif kind=='resumed':
            if p['completed_steps']!=list(completed):
                raise ValueError('Resume event changed committed steps.')
            active=None
        elif kind=='completed':
            if active is not None or len(completed)!=len(steps) or p['completed_steps']!=list(completed):
                raise ValueError('Workflow completed before every step committed.')
        else:
            raise ValueError('Unknown workflow event or repeated plan.')
        last=kind
    return planned,completed,attempts,active,last


def _verify_commits(store,completed, *, job_id=None, implementation_sha256=None, verified_references=None):
    for step_id, value in completed.items():
        refs=value['artifacts']
        _check_references(store,refs,verified=verified_references)
        if (len(refs)!=2 or not refs[0]['file'].endswith('.json')
                or refs[1]['file']!=Path(refs[0]['file']).with_suffix('.html').name):
            raise ValueError('Completed step needs its matching report JSON and HTML.')
        if value['input_references']:
            _check_references(store,value['input_references'],verified=verified_references)
        if job_id is not None:
            record = _json(_bytes(store.root/refs[0]['file'], MAX_REPORT))
            expected = {'job_id':job_id, 'step_id':step_id, 'attempt':value['attempt'],
                        'implementation_sha256':implementation_sha256}
            if (not isinstance(record,dict) or record.get('workflow_context') != expected
                    or record.get('implementation_sha256') != implementation_sha256
                    or record.get('run_id') != Path(refs[0]['file']).stem
                    or ('artifact_publication' in record and record['artifact_publication'] != {'schema_version':1,'mode':'workflow'})):
                raise ValueError('Committed report identity/context disagrees with its receipt.')


def workflow_status(store,job_id):
    """Read and verify state/artifacts; never create files or alter event history."""
    events,_=_events(store,job_id)
    plan,completed,attempts,active,last=_state(events)
    _verify_commits(store,completed,job_id=job_id,implementation_sha256=plan['implementation_sha256'])
    status=last if last in {'completed','cancelled','failed','interrupted','planned'} else 'incomplete'
    # A resumed failed/interrupted job acquires the lease before validating its
    # previous receipts. That validation is active work even before 'resumed'.
    if status not in {'completed','cancelled'}:
        try:
            with _lease(store,job_id,create=False):
                pass
        except RuntimeError:
            status='running'
    from .workflow_control import cancellation_request
    return {'job_id':job_id,'name':plan['config']['name'],'status':status,'last_event':last,'event_count':len(events),
            'cancellation_requested':cancellation_request(store,job_id) is not None,
            'config_sha256':plan['config_sha256'],'implementation_sha256':plan['implementation_sha256'],
            'completed_steps':list(completed),'total_steps':len(plan['config']['steps']),
            'active_step':active['step_id'] if active else None,'attempts':attempts,
            'outputs':{key:value['artifacts'] for key,value in completed.items()},
            'resume_semantics':'Only hash-verified commits are reusable. Retried uncommitted steps can leave prior artifacts; execution is not exactly once.'}


def _contracts(config):
    from .research_contracts import research_contract
    by_step,definitions={},{}
    for step in config['steps']:
        if step['operation']!='verify_study':
            contract=research_contract(step['operation'])
            by_step[step['id']]=contract['sha256']
            definitions[contract['sha256']]=contract['specification']
    return {'by_step':by_step,'definitions':definitions}


def _execute_step(store,step,context,input_filename):
    from .monthly_operations import OPERATIONS as monthly_operations, execute_monthly
    if step['operation'] in monthly_operations:
        return execute_monthly(store,step,context,input_filename,_runtime())
    if step['operation']=='verify_study':
        record=replay_report(store.root/input_filename)
        record.update(engine_version=__version__,implementation_sha256=context['implementation_sha256'],workflow_context=context)
        return save_report(store,record)
    from .research_contracts import research_contract, validate_research_coverage
    if step['operation']=='synthetic_seasonality':
        seed=step['parameters']['seed']
        values=np.random.default_rng(seed).normal(.005,.05,(687,54)); values[:,-2]=.0015
        frame=pd.DataFrame(values,index=pd.period_range('1969-07',periods=687,freq='M'),
                           columns=[f'I{i:02d}' for i in range(49)]+list(FACTOR_COLUMNS))
        identity={'provider':'synthetic','source_scope':'synthetic_seasonality_workflow','seed':seed,'months':687,'assets':49}
    else:
        frame,identity=fetch_seasonality_inputs()
    coverage=validate_research_coverage(frame,step['operation'])
    contract=research_contract(step['operation'])
    _,fingerprint=pack_inputs(frame)
    identity={**identity,'input_sha256':fingerprint}
    repeats=step['parameters']['bootstrap_repeats']
    plan=register_study_plan(store,seasonality_protocol(repeats),seasonality_specs(),identity,'2017-01-01',str(frame.index[-1].end_time.date()))
    try:
        record=run_seasonality_study(frame,repeats=repeats)
        if step['operation']=='synthetic_seasonality':
            record['data_kind']='synthetic'
        record.update(data_identity=identity,experiment_plan=plan,engine_version=__version__,runtime=_runtime(),
                      implementation_sha256=context['implementation_sha256'],workflow_context=context,
                      research_contract=contract,coverage_audit=coverage)
        return save_report(store,record)
    except BaseException as exc:
        try:
            record_attempt_failure(store,plan,step['operation'],exc,implementation_sha256=context['implementation_sha256'])
        except (ValueError,RuntimeError,OSError):
            pass  # The workflow event below independently records the failed attempt.
        raise


def run_workflow(store,config_path,resume=None):
    """Execute an allowlisted workflow or resume verified unfinished work."""
    from .network import network_policy
    from .workflow_control import check_cancellation, WorkflowCancelled
    config=validate_workflow(config_path)
    from .research_reviews import check_workflow_review
    check_workflow_review(store,config)
    job_id=_job_id(resume) if resume is not None else uuid4().hex[:16]
    code=implementation_digest(); runtime=_runtime(); catalog=_catalog_hash(); contracts=_contracts(config)
    if code!=_LOADED_IMPLEMENTATION:
        raise ValueError('Implementation changed since this process loaded; restart Python before running a workflow.')
    if resume is None and store.usage_bytes()+EVENT_RESERVE+1 > store.max_bytes:
        raise ValueError('Workflow requires 128 KiB of event/failure headroom; history is never deleted.')
    external=({s['id']:_input_references(store,s['input_file']) for s in config['steps'] if 'input_file' in s}
              if resume is None else None)
    with _lease(store,job_id,create=resume is None):
        if resume is None:
            events=[]; previous=None
            payload={'config':config,'config_sha256':_hash(config),'implementation_sha256':code,'runtime':runtime,
                     'catalog_sha256':catalog,'research_contracts':contracts,'external_inputs':external}
            previous=_append(store,job_id,events,previous,'planned',payload)
        else:
            events,previous=_events(store,job_id)
            planned,committed,_,_,last=_state(events)
            if last=='cancelled':
                raise ValueError('Cancelled workflow is terminal; start an explicit new workflow to run again.')
            if (planned['config']!=config or planned['implementation_sha256']!=code or planned['runtime']!=runtime
                    or planned['catalog_sha256']!=catalog or planned['research_contracts']!=contracts):
                raise ValueError('Workflow configuration, code, runtime, catalog or research contract changed; start an explicit new workflow.')
            for refs in planned['external_inputs'].values():
                _check_references(store,refs)
            _verify_commits(store,committed,job_id=job_id,implementation_sha256=code)
            if last=='completed':
                result=workflow_status(store,job_id); result['reused_completed_steps']=len(committed)
                return result
            if store.usage_bytes()+EVENT_RESERVE > store.max_bytes:
                raise ValueError('Workflow resume requires 128 KiB of event/failure headroom.')
            previous=_append(store,job_id,events,previous,'resumed',{'completed_steps':list(committed),
                'warning':'Uncommitted prior artifacts may remain. Only committed steps are reused.'})
        planned,committed,attempts,_,_=_state(events)
        reused=len(committed)
        operation_store=BoundedStore(store.root,max_bytes=store.max_bytes-EVENT_RESERVE)
        for step in config['steps'][len(committed):]:
            input_filename=None; refs=[]; started=False
            try:
                check_cancellation(store,job_id)
                check_workflow_review(store,config)
                if implementation_digest()!=code:
                    raise ValueError('Implementation changed during workflow execution.')
                if 'input_file' in step:
                    input_filename=step['input_file']; refs=_input_references(store,input_filename)
                    if refs!=planned['external_inputs'][step['id']]:
                        raise ValueError('External workflow input changed after planning.')
                elif 'input_step' in step:
                    input_filename=committed[step['input_step']]['artifacts'][0]['file']
                    _verify_commits(store,{step['input_step']:committed[step['input_step']]},job_id=job_id,implementation_sha256=code)
                    refs=_input_references(store,input_filename)
                attempt=attempts.get(step['id'],0)+1
                previous=_append(store,job_id,events,previous,'step_started',
                                 {'step_id':step['id'],'attempt':attempt,'input_references':refs})
                started=True
                context={'job_id':job_id,'step_id':step['id'],'attempt':attempt,'implementation_sha256':code}
                begin=time.perf_counter()
                allowed=SOURCE_URLS if step['operation']=='seasonality_study' else frozenset()
                with network_policy(config['allow_network'] and bool(allowed),allowed), workflow_publication(context):
                    outputs=_execute_step(operation_store,step,context,input_filename)
                check_cancellation(store,job_id)
                artifacts=[_reference(store,Path(outputs[k]).name) for k in ('json','html')]
                if refs:
                    _check_references(store,refs)
                if implementation_digest()!=code:
                    raise ValueError('Implementation changed before workflow output commit.')
                check_workflow_review(store,config)
                if artifacts[1]['file']!=Path(artifacts[0]['file']).with_suffix('.html').name:
                    raise ValueError('Workflow output JSON and HTML identity mismatch.')
                output_record = _json(_bytes(store.root/artifacts[0]['file'], MAX_REPORT))
                if (not isinstance(output_record, dict) or output_record.get('workflow_context') != context
                        or output_record.get('implementation_sha256') != code
                        or output_record.get('artifact_publication') != {'schema_version':1,'mode':'workflow'}
                        or output_record.get('run_id') != Path(artifacts[0]['file']).stem):
                    raise ValueError('Workflow output identity/context does not match its attempt.')
                commit={'step_id':step['id'],'attempt':attempt,'input_references':refs,'artifacts':artifacts,
                        'duration_seconds':time.perf_counter()-begin}
                previous=_append(store,job_id,events,previous,'step_succeeded',commit)
                committed[step['id']]=commit
            except BaseException as exc:
                kind='cancelled' if isinstance(exc,WorkflowCancelled) else 'interrupted' if isinstance(exc,(KeyboardInterrupt,SystemExit)) else 'failed'
                try:
                    _append(store,job_id,events,previous,kind,{'step_id':step['id'] if started else None,
                        'error_type':type(exc).__name__,'error_summary':str(exc)[:1000],
                        'uncommitted_artifacts':'Any files published without step_succeeded remain uncommitted and are not reused.'})
                except (ValueError,RuntimeError,OSError):
                    pass  # Kernel lease releases; lack of terminal event is observable as incomplete.
                if isinstance(exc,(KeyboardInterrupt,SystemExit)):
                    raise
                if isinstance(exc,WorkflowCancelled):
                    raise RuntimeError('Workflow '+job_id+' cancelled; preserved uncommitted output is not reused.') from exc
                raise RuntimeError('Workflow '+job_id+' failed; inspect workflow-status before resume. '+str(exc)) from exc
        previous=_append(store,job_id,events,previous,'completed',{'completed_steps':list(committed)})
        result=workflow_status(store,job_id); result['reused_completed_steps']=reused
        return result
