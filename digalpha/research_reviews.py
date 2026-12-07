"""Small, immutable human reviews bound to sources and registered offline protocols.

Prose is evidence supplied by a reviewer, never executable code or automatic alpha.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from . import __version__
from .integrity import implementation_digest, read_bounded_json
from .research_inbox import _utc, feed_history

NAME=re.compile(r'review-[0-9a-f]{64}\.json')
LIMIT=32*1024
MAX_REVIEWS=128
TEXT_FIELDS={'reviewer','reason','formula','evidence_url','evidence_location','required_fields',
             'availability_lag','universe','implementation_difference','evaluation_plan'}
DRAFT_FIELDS={'source','previous_review','decision','protocol'}


def _dump(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


def _digest(value):
    return hashlib.sha256(_dump(value).encode()).hexdigest()


def source_anchor(store,source_type,source_id,*,feed_history_result=None):
    if source_type=='catalog':
        from .factors import catalog
        matches=[s for s in catalog()['sources'] if s['id']==source_id]
        if not matches: raise ValueError('Unknown catalog source ID.')
        metadata=matches[0]; reference=None
    elif source_type=='feed':
        states,stats=feed_history(store) if feed_history_result is None else feed_history_result
        if stats['quarantined_files']: raise ValueError('Incomplete feed history requires inspection.')
        matches=[(s['latest'][source_id]['observed_utc'],key,s) for key,s in states.items() if source_id in s['entries']]
        if not matches: raise ValueError('Unknown retained paper ID.')
        state=max(matches,key=lambda v:(v[0],v[1]))[2]
        metadata=state['entries'][source_id]; reference=state['latest'][source_id]['record']
    else: raise ValueError('Source type must be catalog or feed.')
    return {'type':source_type,'id':source_id,'metadata':metadata,'metadata_sha256':_digest(metadata),'reference':reference}


def _validate_draft(draft):
    if not isinstance(draft,dict) or set(draft)!=DRAFT_FIELDS: raise ValueError('Invalid review draft fields.')
    source=draft['source']
    if (not isinstance(source,dict) or set(source)!={'type','id','metadata','metadata_sha256','reference'}
            or not isinstance(source['type'],str) or source['type'] not in {'catalog','feed'} or not isinstance(source['id'],str)
            or not 1<=len(source['id'])<=100 or not isinstance(source['metadata'],dict)
            or source['metadata_sha256']!=_digest(source['metadata'])):
        raise ValueError('Invalid review source anchor.')
    previous=draft['previous_review']
    if previous is not None and (not isinstance(previous,str) or not NAME.fullmatch(previous)):
        raise ValueError('Invalid previous review identity.')
    d=draft['decision']
    if (not isinstance(d,dict) or set(d)!=TEXT_FIELDS|{'status','data_status'}
            or not isinstance(d['status'],str) or d['status'] not in {'draft','reviewed','deferred','rejected'}
            or not isinstance(d['data_status'],str) or d['data_status'] not in {'missing','saved_proxy','synthetic'}):
        raise ValueError('Invalid review disposition or data status.')
    for key in TEXT_FIELDS:
        if not isinstance(d[key],str) or len(d[key])>1200 or any(ord(c)<32 and c not in '\n\t' for c in d[key]):
            raise ValueError('Review fields must be bounded text, at most 1200 characters each.')
    if d['status']!='draft' and any(not d[k].strip() for k in ('reviewer','reason')):
        raise ValueError('A disposition requires reviewer and reason.')
    if d['status']=='reviewed':
        if any(not d[k].strip() for k in TEXT_FIELDS): raise ValueError('A reviewed source requires every evidence and protocol field.')
        url=urlsplit(d['evidence_url'])
        if url.scheme!='https' or not url.hostname or url.username or url.password:
            raise ValueError('Original-method evidence requires an HTTPS source URL.')
    protocol=draft['protocol']
    if protocol is not None:
        if not isinstance(protocol,dict) or set(protocol)!={'operation','parameters','input_file','contract_sha256'}:
            raise ValueError('Invalid registered protocol binding.')
        from .operation_registry import operation_spec
        spec=operation_spec(protocol['operation'])
        if spec['network'] or protocol['operation']=='verify_study':
            raise ValueError('Review plans support registered offline research operations only; data acquisition is deferred.')
        if not isinstance(protocol['contract_sha256'],str) or not re.fullmatch('[0-9a-f]{64}',protocol['contract_sha256']):
            raise ValueError('A protocol must pin its scientific contract hash.')
        from .workflows import _normalized
        _normalized(_configuration(protocol))


def _configuration(protocol):
    step={'id':'study','operation':protocol['operation'],'parameters':protocol['parameters']}
    if protocol['input_file'] is not None: step['input_file']=protocol['input_file']
    return {'schema_version':1,'name':'Reviewed offline research protocol','allow_network':False,
            'steps':[step,{'id':'verify','operation':'verify_study','input_step':'study'}]}


def review_history(store):
    paths=sorted(store.root.glob('review-*'))
    if len(paths)>MAX_REVIEWS: raise ValueError('Review history exceeds 128 records; archive explicitly.')
    records={}; children={}; heads={}
    for path in paths:
        if not NAME.fullmatch(path.name): raise ValueError('Invalid review artifact name.')
        record,payload=read_bounded_json(path,maximum=LIMIT)
        if path.name!='review-'+hashlib.sha256(payload).hexdigest()+'.json': raise ValueError('Review content hash mismatch.')
        if (set(record)!=DRAFT_FIELDS|{'kind','schema_version','created_utc','engine_version','implementation_sha256','plan'}
                or record['kind']!='research_review' or type(record['schema_version']) is not int or record['schema_version']!=1):
            raise ValueError('Invalid immutable review schema.')
        _validate_draft({k:record[k] for k in DRAFT_FIELDS}); _utc(record['created_utc'])
        if (not isinstance(record['implementation_sha256'],str) or not re.fullmatch('[0-9a-f]{64}',record['implementation_sha256'])
                or not isinstance(record['engine_version'],str) or not 1<=len(record['engine_version'])<=80):
            raise ValueError('Invalid review implementation identity.')
        _validate_plan(record)
        records[path.name]=record
    for name,record in records.items():
        key=(record['source']['type'],record['source']['id']); previous=record['previous_review']
        if previous is not None:
            if previous not in records: raise ValueError('Missing previous review; preserve the entire history.')
            prior=records[previous]
            if key!=(prior['source']['type'],prior['source']['id']) or _utc(record['created_utc'])<_utc(prior['created_utc']):
                raise ValueError('Invalid review lineage.')
        edge=(key,previous)
        if edge in children: raise ValueError('Forked review history requires inspection.')
        children[edge]=name
    for name,record in records.items():
        key=(record['source']['type'],record['source']['id'])
        if (key,name) not in children:
            if key in heads: raise ValueError('Disconnected review history.')
            heads[key]=name
    if len(heads)!=len({(r['source']['type'],r['source']['id']) for r in records.values()}):
        raise ValueError('Cyclic review history.')
    return records,heads


def _validate_plan(record):
    plan=record['plan']
    executable=record['decision']['status']=='reviewed' and record['decision']['data_status']!='missing' and record['protocol'] is not None
    if not executable:
        if plan is not None: raise ValueError('Non-executable review contains an execution plan.')
        return
    if not isinstance(plan,dict) or set(plan)!={'configuration','contract','input_references','input_provenance','interpretation'}:
        raise ValueError('Invalid frozen review plan.')
    from .workflows import _normalized,_reference_shapes
    if plan['configuration']!=_normalized(_configuration(record['protocol'])): raise ValueError('Review plan configuration mismatch.')
    contract=plan['contract']
    if (not isinstance(contract,dict) or set(contract)!={'sha256','specification'}
            or not isinstance(contract['specification'],dict)
            or contract['sha256']!=record['protocol']['contract_sha256']
            or contract['sha256']!=hashlib.sha256(json.dumps(contract['specification'],sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()):
        raise ValueError('Frozen scientific contract hash mismatch.')
    _reference_shapes(plan['input_references'],allow_empty=True)
    synthetic=record['protocol']['operation']=='synthetic_seasonality'
    if (plan['input_provenance']!=record['decision']['data_status'] or
            (synthetic and plan['input_provenance']!='synthetic') or (bool(plan['input_references'])==synthetic)):
        raise ValueError('Input provenance must distinguish synthetic engineering from saved research proxies.')
    if plan['interpretation']!='registered_protocol_adaptation_not_paper_replication':
        raise ValueError('Review plans cannot claim automatic paper replication.')


def review_template(store,source_type,source_id,*,operation=None,input_file=None):
    _,heads=review_history(store)
    protocol=None
    if operation:
        from .operation_registry import operation_spec
        from .research_contracts import research_contract
        spec=operation_spec(operation)
        protocol={'operation':operation,'parameters':{'bootstrap_repeats':spec.get('default_repeats',999)},
                  'input_file':input_file,'contract_sha256':research_contract(operation)['sha256']}
    draft={'source':source_anchor(store,source_type,source_id),'previous_review':heads.get((source_type,source_id)),
           'decision':{**{key:'' for key in sorted(TEXT_FIELDS)},'status':'draft','data_status':'missing'},'protocol':protocol}
    _validate_draft(draft)
    return draft


def submit_review(store,draft):
    _validate_draft(draft)
    with store.lock('.experiment.lock'):
        records,heads=review_history(store)
        source=draft['source']; key=(source['type'],source['id']); latest=heads.get(key)
        if source!=source_anchor(store,*key): raise ValueError('Source metadata changed; refresh and review the new version.')
        if (latest and all(records[latest][k]==draft[k] for k in ('source','decision','protocol'))
                and records[latest]['implementation_sha256']==implementation_digest()):
            return {'status':'unchanged','file':latest,'new_files':0}
        if draft['previous_review']!=latest: raise ValueError('Stale review draft; refresh before submitting a revision.')
        if len(records)>=MAX_REVIEWS: raise ValueError('Review history reached 128 records; old reviews retained.')
        record={**draft,'kind':'research_review','schema_version':1,'created_utc':datetime.now(timezone.utc).isoformat(),
                'engine_version':__version__,'implementation_sha256':implementation_digest(),'plan':None}
        p=draft['protocol']; d=draft['decision']
        if p is not None:
            from .research_contracts import research_contract
            contract=research_contract(p['operation'])
            if contract['sha256']!=p['contract_sha256']: raise ValueError('Scientific contract changed; refresh the draft.')
        if d['status']=='reviewed' and d['data_status']!='missing' and p is not None:
            from .workflows import _normalized,_input_references
            from .operation_registry import operation_spec
            from .report_refs import read_report_reference
            references=[]
            provenance='synthetic'
            if p['input_file'] is not None:
                read_report_reference(store.root/p['input_file'],operation_spec(p['operation'])['input_kind'])
                from .monthly_operations import load_mixture_input,coverage
                from .study_inputs import load_size_input_report
                path=store.root/p['input_file']
                if p['operation']=='factor_mixture': frame,_,kind=load_mixture_input(path)
                else: frame,_,_,kind=load_size_input_report(path)
                coverage(frame,p['operation'])
                provenance='synthetic' if kind=='synthetic' else 'saved_proxy'
                references=_input_references(store,p['input_file'])
            record['plan']={'configuration':_normalized(_configuration(p)),'contract':contract,'input_references':references,
                            'input_provenance':provenance,
                            'interpretation':'registered_protocol_adaptation_not_paper_replication'}
        _validate_plan(record)
        payload=_dump(record)
        if len(payload.encode())>LIMIT: raise ValueError('Review exceeds 32 KiB; retain concise evidence and links only.')
        name='review-'+hashlib.sha256(payload.encode()).hexdigest()+'.json'
        store.write_bundle({name:payload},collection=True)
    return {'status':'saved','file':name,'new_files':1,'execution_planned':record['plan'] is not None}


def check_review_plan(store,name,*,history=None,current_anchor=None):
    if not isinstance(name,str) or not NAME.fullmatch(name): raise ValueError('Expected a plain immutable review filename.')
    records,heads=review_history(store) if history is None else history
    if name not in records: raise ValueError('Review not found.')
    record=records[name]; key=(record['source']['type'],record['source']['id'])
    if heads[key]!=name: raise ValueError('Review has been superseded.')
    anchor=source_anchor(store,*key) if current_anchor is None else current_anchor
    if record['source']!=anchor: raise ValueError('Source metadata changed; a new review is required.')
    if record['plan'] is None: raise ValueError('Review is not executable: evidence, data or implementation is pending.')
    if record['implementation_sha256']!=implementation_digest(): raise ValueError('Implementation changed; submit a new reviewed revision.')
    from .research_contracts import research_contract
    from .workflows import _input_references
    plan=record['plan']; protocol=record['protocol']
    if plan['contract']!=research_contract(protocol['operation']): raise ValueError('Scientific contract changed.')
    actual=[] if protocol['input_file'] is None else _input_references(store,protocol['input_file'])
    if actual!=plan['input_references']: raise ValueError('Reviewed input closure changed.')
    return {**plan['configuration'],'research_review':name}


def check_workflow_review(store,config):
    name=config.get('research_review')
    if name is not None and check_review_plan(store,name)!=config:
        raise ValueError('Workflow differs from the reviewed, frozen protocol.')


def review_index(store):
    records,heads=review_history(store); entries=[]
    feed_snapshot=None; feed_error=None
    if any(key[0]=='feed' for key in heads):
        try: feed_snapshot=feed_history(store)
        except (ValueError,OSError) as exc: feed_error=str(exc)
    for key,name in sorted(heads.items()):
        r=records[name]; status='not_planned'; detail=None
        anchor=None; source_status='unavailable'
        try:
            if key[0]=='feed' and feed_error: raise ValueError(feed_error)
            anchor=source_anchor(store,*key,feed_history_result=feed_snapshot)
            source_status='current' if anchor==r['source'] else 'changed'
            if r['plan'] is not None:
                check_review_plan(store,name,history=(records,heads),current_anchor=anchor); status='ready'
        except (ValueError,OSError) as exc:
            if r['plan'] is not None: status='blocked'
            detail=str(exc)
        entries.append({'source_type':key[0],'source_id':key[1],'file':name,'status':r['decision']['status'],
                        'source_status':source_status,
                        'data_status':r['decision']['data_status'],'execution_status':status,'detail':detail,
                        'reason':r['decision']['reason']})
    return {'kind':'research_review_index','review_records':len(records),'entries':entries,'network_calls':0,'llm_calls':0,
            'limitations':['Human evidence is not automatically verified; prose formulas are never executed.',
                           'Plans run a registered adaptation, not a new formula inferred from a paper.',
                           'Reviews and historical replays do not establish new market evidence or tradable alpha.']}


def workflow_toml(config):
    # Only validated, normalized scalar keys and integer parameters are emitted.
    from .workflows import _normalized
    config=_normalized(config)
    lines=['schema_version = 1','name = '+json.dumps(config['name']),'allow_network = false',
           'research_review = '+json.dumps(config['research_review'])]
    for step in config['steps']:
        lines.extend(['','[[steps]]','id = '+json.dumps(step['id']),'operation = '+json.dumps(step['operation'])])
        for key in ('input_file','input_step'):
            if key in step: lines.append(key+' = '+json.dumps(step[key]))
        if step['parameters']:
            lines.append('[steps.parameters]')
            lines.extend(key+' = '+str(value) for key,value in sorted(step['parameters'].items()))
    return '\n'.join(lines)+'\n'
