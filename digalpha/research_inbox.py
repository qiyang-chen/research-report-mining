"""Append-only feed deltas, bounded offline inbox, no full-paper downloads."""
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re

from .integrity import read_bounded_json
from .network import network_policy, request_bytes
from .research_feeds import FEEDS, MAX_RESPONSE, MAX_ITEMS, digest, parse_feed, validate_entry
from .report import save_report

MAX_DELTAS=256
MAX_PAPERS=1000
RECORD_LIMIT=256*1024
NAME=re.compile(r'(?:run-)?feed-\d{8}T\d{6}Z-[0-9a-f]{8}\.json')


def _utc(value):
    if not isinstance(value,str): raise ValueError('Feed observation time must be UTC.')
    parsed=datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.utcoffset().total_seconds()!=0:
        raise ValueError('Feed observation time must be UTC.')
    return parsed


def _reference(path,payload):
    return {'file':path.name,'bytes':len(payload),'sha256':hashlib.sha256(payload).hexdigest()}


def feed_history(store):
    grouped={key:[] for key in FEEDS}; filenames=[]; read_bytes=0; quarantined=[]
    paths=sorted([*store.root.glob('run-feed-*.json'),*store.root.glob('feed-*.json')])
    if len(paths)>MAX_DELTAS: raise ValueError('Feed history exceeds 256 deltas; archive explicitly.')
    for companion in store.root.glob('run-feed-*.html'):
        if not companion.with_suffix('.json').is_file(): quarantined.append(companion.name)
    for path in paths:
        if not NAME.fullmatch(path.name): raise ValueError('Invalid feed report filename.')
        companion=path.with_suffix('.html')
        legacy=path.name.startswith('run-feed-')
        if legacy and (companion.is_symlink() or not companion.is_file() or not 0<companion.stat().st_size<=2*1024**2):
            quarantined.append(path.name); continue
        record,payload=read_bounded_json(path,maximum=RECORD_LIMIT); read_bytes+=len(payload)
        fields={'kind','schema_version','feed_id','feed','sequence','previous_reference','retrieved_utc',
                'response_bytes','response_sha256','window_ids','upserts','counts','engine_version','implementation_sha256',
                'is_new_market_validation','raw_data_retained','run_id','created_utc','artifact_publication'}
        if (set(record)!=fields or record['kind']!='research_feed_delta' or type(record['schema_version']) is not int
                or record['schema_version']!=(1 if legacy else 2) or not isinstance(record['feed_id'],str) or record['feed_id'] not in FEEDS or record['feed']!=FEEDS[record['feed_id']]
                or record['run_id']!=path.stem or record['artifact_publication']!={'schema_version':1,'mode':'standalone'}
                or type(record['sequence']) is not int or not 1<=record['sequence']<=MAX_DELTAS
                or type(record['response_bytes']) is not int or not 1<=record['response_bytes']<=MAX_RESPONSE
                or not isinstance(record['response_sha256'],str) or not re.fullmatch('[0-9a-f]{64}',record['response_sha256'])
                or not isinstance(record['implementation_sha256'],str) or not re.fullmatch('[0-9a-f]{64}',record['implementation_sha256'])
                or record['is_new_market_validation'] is not False or record['raw_data_retained'] is not False):
            raise ValueError('Invalid feed delta identity or provenance.')
        _utc(record['retrieved_utc']); _utc(record['created_utc'])
        previous=record['previous_reference']
        if previous is not None and (not isinstance(previous,dict) or set(previous)!={'file','bytes','sha256'}
                or not isinstance(previous['file'],str) or not NAME.fullmatch(previous['file'])
                or type(previous['bytes']) is not int or not 1<=previous['bytes']<=RECORD_LIMIT
                or not isinstance(previous['sha256'],str) or not re.fullmatch('[0-9a-f]{64}',previous['sha256'])):
            raise ValueError('Invalid previous feed delta reference.')
        window=record['window_ids']; upserts=record['upserts']
        if (not isinstance(window,list) or len(window)>MAX_ITEMS
                or any(not isinstance(i,str) or not re.fullmatch('paper_[0-9a-f]{24}',i) for i in window)
                or len(set(window))!=len(window) or window!=sorted(window)
                or not isinstance(upserts,list) or len(upserts)>MAX_ITEMS): raise ValueError('Invalid feed delta bounds.')
        for entry in upserts: validate_entry(entry,record['feed_id'])
        if len({e['paper_id'] for e in upserts})!=len(upserts): raise ValueError('Duplicate feed delta entries.')
        grouped[record['feed_id']].append((record,_reference(path,payload)))
        filenames.append(path.name)
    states={}
    for feed_id,records in grouped.items():
        entries={}; reference=None; last=None; window=[]; first={}; latest={}
        for sequence,(record,ref) in enumerate(sorted(records,key=lambda r:r[0]['sequence']),1):
            if record['sequence']!=sequence or record['previous_reference']!=reference:
                raise ValueError('Feed delta chain is missing, duplicated or changed.')
            if last is not None and _utc(record['retrieved_utc'])<=_utc(last): raise ValueError('Feed observations are out of order.')
            added=changed=0
            for entry in record['upserts']:
                key=entry['paper_id']
                if key not in record['window_ids']: raise ValueError('Delta entry absent from observed feed window.')
                if key not in entries: added+=1; first[key]=record['retrieved_utc']
                elif digest(entries[key])!=digest(entry): changed+=1
                else: raise ValueError('Unchanged entry was unnecessarily duplicated.')
                entries[key]=entry; latest[key]={'observed_utc':record['retrieved_utc'],'record':ref}
            if len(entries)>MAX_PAPERS or set(record['window_ids'])-set(entries):
                raise ValueError('Feed history exceeds paper bound or omits a first-seen paper.')
            expected={'added':added,'revised':changed,'unchanged':len(record['window_ids'])-added-changed,
                      'left_latest_window':len(set(window)-set(record['window_ids']))}
            if record['counts']!=expected or any(type(v) is not int for v in record['counts'].values()):
                raise ValueError('Feed delta counts do not match retained metadata.')
            reference=ref; last=record['retrieved_utc']; window=record['window_ids']
        states[feed_id]={'entries':entries,'first':first,'latest':latest,'reference':reference,'last_change_utc':last,
                         'window_ids':window,'sequence':len(records)}
    if len({key for state in states.values() for key in state['entries']})>MAX_PAPERS:
        raise ValueError('Inbox exceeds 1000 unique papers; archive explicitly.')
    return states,{'delta_files':len(paths),'bytes_read':read_bytes,'files':filenames,'quarantined_files':quarantined}


def poll_feed(store,feed_id):
    if feed_id not in FEEDS: raise ValueError('Unknown official research feed.')
    observed=datetime.now(timezone.utc).isoformat(); source=FEEDS[feed_id]
    with network_policy(True,[source['url']]): payload=request_bytes(source['url'],max_bytes=MAX_RESPONSE)
    entries=parse_feed(payload,feed_id)
    with store.lock('.experiment.lock'):
        states,stats=feed_history(store); state=states[feed_id]
        if stats['quarantined_files']: raise ValueError('Incomplete feed report pair requires review before another poll.')
        if state['last_change_utc'] is not None and _utc(observed)<=_utc(state['last_change_utc']):
            return {'feed_id':feed_id,'status':'stale_poll_ignored','new_files':0}
        upserts=[entry for entry in entries if state['entries'].get(entry['paper_id'])!=entry]
        window=[entry['paper_id'] for entry in entries]
        if not upserts and window==state['window_ids']:
            return {'feed_id':feed_id,'status':'unchanged','checked_utc':observed,'response_bytes':len(payload),
                    'papers_seen':len(entries),'new_files':0,'previous_reference':state['reference']}
        if stats['delta_files']>=MAX_DELTAS: raise ValueError('Feed history reached 256 deltas; no old records deleted.')
        known={key for value in states.values() for key in value['entries']}|set(window)
        if len(known)>MAX_PAPERS: raise ValueError('Inbox exceeds 1000 unique papers.')
        from . import __version__
        from .integrity import implementation_digest
        added=sum(e['paper_id'] not in state['entries'] for e in upserts)
        record={'kind':'research_feed_delta','schema_version':2,'feed_id':feed_id,'feed':dict(source),
                'sequence':state['sequence']+1,'previous_reference':state['reference'],'retrieved_utc':observed,
                'response_bytes':len(payload),'response_sha256':hashlib.sha256(payload).hexdigest(),
                'window_ids':window,'upserts':upserts,'counts':{'added':added,'revised':len(upserts)-added,
                 'unchanged':len(window)-len(upserts),'left_latest_window':len(set(state['window_ids'])-set(window))},
                'engine_version':__version__,'implementation_sha256':implementation_digest(),
                'is_new_market_validation':False,'raw_data_retained':False}
        import json
        if len(json.dumps(record,ensure_ascii=False).encode())>RECORD_LIMIT-1024:
            raise ValueError('Feed delta exceeds its 256 KiB metadata budget.')
        paths=save_report(store,record,namespace='feed',json_only=True)
    return {'feed_id':feed_id,'status':'updated','counts':record['counts'],'response_bytes':len(payload),
            'new_files':1,**paths}


def research_inbox(store,limit=40,priority_only=False):
    if type(limit) is not int or not 1<=limit<=100 or type(priority_only) is not bool:
        raise ValueError('Inbox limit is 1..100 and priority_only must be boolean.')
    states,stats=feed_history(store); combined={}
    for source_id,state in states.items():
        for key,entry in state['entries'].items():
            observation=state['latest'][key]
            origin={'feed_id':source_id,'first_seen_utc':state['first'][key],**observation,
                    'in_latest_feed_window':key in state['window_ids']}
            if key not in combined: combined[key]={'paper':entry,'sources':[],'latest_observation':observation['observed_utc']}
            item=combined[key]; item['sources'].append(origin)
            if observation['observed_utc']>item['latest_observation']:
                item.update(paper=entry,latest_observation=observation['observed_utc'])
    entries=list(combined.values())
    priority=sum(item['paper']['review']['priority']=='factor_related_review' for item in entries)
    if priority_only: entries=[item for item in entries if item['paper']['review']['priority']=='factor_related_review']
    entries.sort(key=lambda item:(item['paper']['review']['priority']!='factor_related_review',item['paper']['paper_id']))
    return {'kind':'research_inbox','status':'needs_attention' if stats['quarantined_files'] else 'ready',
            'total_unique_papers':len(combined),'factor_related_review_count':priority,
            'shown':min(len(entries),limit),'matching':len(entries),'entries':entries[:limit],
            'feed_status':{key:{'last_metadata_change_utc':state['last_change_utc'],'retained_papers':len(state['entries']),
                                'latest_window_papers':len(state['window_ids'])} for key,state in states.items()},
            'read_stats':stats,'network_calls':0,'automatic_scheduling_enabled':None,
            'scheduling_status':'External Windows task state must be queried with tools/research_schedule.ps1 -Mode Status.','llm_calls':0,
            'limitations':['RSS is a recent publication window, not a complete historical archive or real-time push.',
                           'Metadata and abstract excerpts only; no PDF downloaded, no original formula extracted.',
                           'Keyword hints are unreviewed; missing keywords do not imply irrelevance.',
                           'No feed item is promoted into factor evidence or executable code.',
                           'Absence from the current feed never deletes an earlier observation.']}
