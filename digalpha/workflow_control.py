"""Bounded cooperative cancellation; requests never kill an unrelated process."""
from datetime import datetime, timezone
import json

from .integrity import read_bounded_json


class WorkflowCancelled(RuntimeError):
    pass


def cancellation_request(store, job_id):
    from .workflows import _job_id
    path=store.root/('cancel-'+_job_id(job_id)+'.json')
    if not path.exists():
        return None
    record,_=read_bounded_json(path,maximum=4096)
    if (set(record)!={'kind','schema_version','job_id','created_utc','reason'}
            or record['kind']!='workflow_cancel_request' or type(record['schema_version']) is not int
            or record['schema_version']!=1 or record['job_id']!=job_id
            or not isinstance(record['reason'],str) or not 1<=len(record['reason'])<=240
            or not record['reason'].isprintable()):
        raise ValueError('Invalid workflow cancellation request.')
    if not isinstance(record['created_utc'],str):
        raise ValueError('Invalid cancellation timestamp.')
    stamp=datetime.fromisoformat(record['created_utc'])
    if stamp.tzinfo is None or stamp.utcoffset().total_seconds()!=0:
        raise ValueError('Cancellation timestamp must be UTC.')
    return record


def check_cancellation(store, job_id):
    if cancellation_request(store,job_id) is not None:
        raise WorkflowCancelled('Cancellation observed at a safe step boundary; uncommitted output is retained.')


def request_cancellation(store, job_id, reason='Operator requested cancellation'):
    from .workflows import _events, _state
    events,_=_events(store,job_id)
    _,_,_,_,last=_state(events)
    existing=cancellation_request(store,job_id)
    if existing:
        return {'job_id':job_id,'status':'request_already_recorded','request':existing}
    if last in {'completed','cancelled'}:
        raise ValueError('Workflow is already terminal; no cancellation request was written.')
    if not isinstance(reason,str) or not 1<=len(reason)<=240 or not reason.isprintable():
        raise ValueError('Cancellation reason must contain 1..240 printable characters.')
    request={'kind':'workflow_cancel_request','schema_version':1,'job_id':job_id,
             'created_utc':datetime.now(timezone.utc).isoformat(),'reason':reason}
    filename='cancel-'+job_id+'.json'
    try:
        store.write_bundle({filename:json.dumps(request,ensure_ascii=False,separators=(',',':'))})
    except ValueError:
        # A competing request may have won. Never overwrite its reason.
        existing=cancellation_request(store,job_id)
        if existing is None:
            raise
        return {'job_id':job_id,'status':'request_already_recorded','request':existing}
    return {'job_id':job_id,'status':'cancellation_requested','request':request,
            'semantics':'Cooperative before each step and before commit; ongoing numerical work is not forcibly interrupted.'}


def list_workflows(store):
    from .workflows import workflow_status
    jobs=sorted(p.name[len('workflow-'):-len('-0000.json')] for p in store.root.glob('workflow-*-0000.json'))
    if len(jobs)>128:
        raise ValueError('Workflow listing is bounded to 128 jobs.')
    return {'jobs':[workflow_status(store,job) for job in jobs], 'count':len(jobs), 'mutations':0}
