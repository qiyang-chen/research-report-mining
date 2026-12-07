"""One bounded polling cycle; a fixed status file replaces growing poll logs."""
from datetime import datetime, timezone
import json
from pathlib import Path

from .integrity import read_bounded_json
from .research_budget import (STATE_NAME,STATE_LIMIT,RESERVE,CollectionBudgetError,
                              collection_usage,require_collection_space)
from .research_feeds import FEEDS
from .research_inbox import poll_feed, _utc

STATUSES={'updated','unchanged','stale_poll_ignored','failed','blocked_capacity'}


def read_poll_state(root):
    path=Path(root)/STATE_NAME
    if not path.exists() and not path.is_symlink():
        return {'kind':'research_poll_status','schema_version':1,'updated_utc':None,'feeds':{}}
    record,_=read_bounded_json(path,maximum=STATE_LIMIT)
    if (set(record)!={'kind','schema_version','updated_utc','feeds'} or record['kind']!='research_poll_status'
            or type(record['schema_version']) is not int or record['schema_version']!=1
            or not isinstance(record['feeds'],dict) or set(record['feeds'])-set(FEEDS)):
        raise ValueError('Invalid collection status schema.')
    _utc(record['updated_utc'])
    for entry in record['feeds'].values():
        fields={'last_check_utc','last_success_utc','last_status','network_attempted','consecutive_failures',
                'total_failures','last_error','last_failure_utc'}
        if not isinstance(entry,dict) or set(entry)!=fields: raise ValueError('Invalid feed status fields.')
        if not isinstance(entry['last_status'],str) or entry['last_status'] not in STATUSES or type(entry['network_attempted']) is not bool:
            raise ValueError('Invalid feed poll outcome.')
        for key in ('consecutive_failures','total_failures'):
            if type(entry[key]) is not int or not 0<=entry[key]<=10**9: raise ValueError('Invalid failure counter.')
        if entry['consecutive_failures']>entry['total_failures']: raise ValueError('Inconsistent failure counters.')
        for key in ('last_check_utc','last_success_utc','last_failure_utc'):
            if entry[key] is not None: _utc(entry[key])
        if entry['last_check_utc'] is None or (entry['last_error'] is not None and
                (not isinstance(entry['last_error'],str) or len(entry['last_error'])>500)):
            raise ValueError('Invalid feed check time or error.')
    return record


def poll_sources(store,selected):
    if (not isinstance(selected,list) or not selected or any(not isinstance(key,str) or key not in FEEDS for key in selected)
            or len(set(selected))!=len(selected)):
        raise ValueError('Select unique registered research feed IDs.')
    results=[]
    with store.lock('.research-poll.lock'):
        state=read_poll_state(store.root)
        for key in selected:
            checked=datetime.now(timezone.utc).isoformat(); network_attempted=False
            try:
                with store.lock(): require_collection_space(store,1)
                network_attempted=True
                result=poll_feed(store,key)
            except CollectionBudgetError as exc:
                result={'feed_id':key,'status':'blocked_capacity','error':str(exc)[:500],'new_files':0}
            except (ValueError,RuntimeError,OSError) as exc:
                result={'feed_id':key,'status':'failed','error':str(exc)[:500],'new_files':0}
            previous=state['feeds'].get(key,{})
            failed=result['status'] in {'failed','blocked_capacity'}
            success=result['status'] in {'updated','unchanged'}
            entry={'last_check_utc':checked,'last_success_utc':checked if success else previous.get('last_success_utc'),
                   'last_status':result['status'],'network_attempted':network_attempted,
                   'consecutive_failures':min(10**9,previous.get('consecutive_failures',0)+1) if failed else 0,
                   'total_failures':min(10**9,previous.get('total_failures',0)+int(failed)),
                   'last_error':result['error'] if failed else previous.get('last_error'),
                   'last_failure_utc':checked if failed else previous.get('last_failure_utc')}
            state['feeds'][key]=entry; results.append(result)
        state['updated_utc']=datetime.now(timezone.utc).isoformat()
        status_saved=True; status_error=None
        try: store.replace_derived(STATE_NAME,json.dumps(state,ensure_ascii=False,separators=(',',':')))
        except (ValueError,RuntimeError,OSError) as exc: status_saved=False; status_error=str(exc)[:500]
    code=3 if any(r['status']=='blocked_capacity' for r in results) else 2 if any(r['status']=='failed' for r in results) or not status_saved else 0
    return {'results':results,'exit_code':code,'collection':collection_usage(store.root),
            'status_saved':status_saved,'status_error':status_error,'llm_calls':0,
            'automatic_scheduling_enabled':None,'scheduling_owner':'External Windows Task Scheduler, queried separately.',
            'status_history':'Latest state and bounded failure counters only; no per-poll log or HTML.'}


def polling_status(root, *, selected=None, max_age_minutes=75, now=None):
    from .storage_audit import inspect_storage
    selected=list(FEEDS) if selected is None else selected
    if (not isinstance(selected,list) or not selected or any(not isinstance(k,str) or k not in FEEDS for k in selected)
            or len(set(selected))!=len(selected)):
        raise ValueError('Select unique registered research feed IDs.')
    if type(max_age_minutes) is not int or not 1<=max_age_minutes<=10080:
        raise ValueError('Freshness threshold must be 1..10080 whole minutes.')
    now=datetime.now(timezone.utc) if now is None else now
    if not isinstance(now,datetime) or now.tzinfo is None or now.utcoffset() is None:
        raise ValueError('Freshness checks require an aware current time.')
    now=now.astimezone(timezone.utc)
    storage=inspect_storage(root); usage=collection_usage(root); state=read_poll_state(root)
    blocked=usage['remaining_bytes']<=RESERVE or storage['remaining_bytes']<=RESERVE
    def age(value):
        return None if value is None else (now-datetime.fromisoformat(value.replace('Z','+00:00'))).total_seconds()
    freshness={}
    for key in selected:
        entry=state['feeds'].get(key)
        checked=age(entry['last_check_utc']) if entry else None
        success=age(entry['last_success_utc']) if entry else None
        clock_error=any(v is not None and v < -300 for v in (checked,success))
        failed=entry and entry['last_status'] in {'failed','blocked_capacity'}
        status=('never_checked' if entry is None else 'clock_error' if clock_error else 'failed' if failed else
                'never_succeeded' if success is None else 'stale' if success>max_age_minutes*60 else 'fresh')
        freshness[key]={'status':status,'last_check_age_seconds':checked,'last_success_age_seconds':success}
    states={v['status'] for v in freshness.values()}
    updated_age=age(state['updated_utc'])
    status=('blocked_capacity' if blocked else 'needs_attention' if states & {'clock_error','failed'} or
            (updated_age is not None and updated_age < -300) else 'not_checked' if not state['updated_utc'] else
            'stale' if 'stale' in states else 'incomplete' if states & {'never_checked','never_succeeded'} else 'ready')
    return {'kind':'research_collection_status','status':status,'collection':usage,
            'evaluated_utc':now.isoformat(),'max_age_minutes':max_age_minutes,'future_clock_tolerance_seconds':300,
            'expected_feeds':selected,'freshness':freshness,
            'status_reserve_bytes':RESERVE,'store_used_bytes':storage['used_bytes'],
            'store_limit_bytes':storage['limit_bytes'],'poll_state':state,
            'automatic_scheduling_enabled':None,'network_calls':0,'mutations':0,
            'notes':['Latest status is not an immutable history of every poll.',
                     'Freshness measures successful feed checks, not the publication of new papers.',
                     'Check Windows Task Scheduler separately for enablement, next run and process exit code.',
                     'A full store may prevent status persistence; process exit code remains nonzero.']}
