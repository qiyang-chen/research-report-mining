"""Bounded metadata snapshots with verified, staged restoration. No automatic pruning."""
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import zipfile

from . import __version__
from .doctor import inspect_store
from .integrity import strict_json_loads,validate_artifact_name
from .storage import BoundedStore

LIMIT=32*1024**2
MANIFEST_LIMIT=1024**2
EXCLUDED={'.write.lease','.experiment.lease','.research-poll.lease','library-cache.json','library.html'}
REVIEW_ISSUES={'report_not_admitted','incomplete_report_pair','uncommitted_temporary_artifact'}


def _limit(name):
    if not isinstance(name,str): raise ValueError('Snapshot member names must be strings.')
    if re.fullmatch(r'workflow-[0-9a-f]{16}\.lease',name): return 1
    if re.fullmatch(r'\.pending-(?:derived-)?[0-9a-f]{32}',name): return 2*1024**2
    validate_artifact_name(name)
    if re.fullmatch(r'feed-\d{8}T\d{6}Z-[0-9a-f]{8}\.json',name): return 256*1024
    if name=='research-poll-state.json': return 8192
    if re.fullmatch(r'review-[0-9a-f]{64}\.json',name): return 32*1024
    if name.startswith('run-') and name.endswith(('.json','.html')): return 2*1024**2
    if re.fullmatch(r'plan-[0-9a-f]{16}\.json',name): return 128*1024
    if re.fullmatch(r'workflow-[0-9a-f]{16}-\d{4}\.json',name): return 64*1024
    if re.fullmatch(r'cancel-[0-9a-f]{16}\.json',name): return 4096
    if name=='llm_usage.json': return 16384
    raise ValueError('Snapshot contains an unsupported managed filename: '+name)


def _canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()


def _digest(value):
    return hashlib.sha256(value).hexdigest()


def _read(path,maximum):
    if path.is_symlink() or not path.is_file() or path.stat().st_size>maximum:
        raise ValueError('Snapshot inputs must be ordinary bounded files.')
    with path.open('rb') as stream:
        value=stream.read(maximum+1)
    if len(value)>maximum:
        raise ValueError('Snapshot input grew beyond its bound.')
    return value


def _destination(value):
    path=Path(value)
    if path.is_symlink() or path.exists():
        raise ValueError('Snapshot destination must not already exist.')
    path=path.resolve()
    if not path.parent.is_dir():
        raise ValueError('Snapshot destination parent must already exist.')
    return path


def _check_health(root):
    health=inspect_store(root)
    if any(i['issue'] not in REVIEW_ISSUES for i in health['issues']):
        raise ValueError('Snapshot store has unverifiable structural or workflow receipts; inspect doctor first.')
    return health


class _BoundedSink:
    def __init__(self,stream): self.stream=stream
    def write(self,data):
        if self.stream.tell()+len(data)>LIMIT:
            raise ValueError('Snapshot compressed output exceeds 32 MiB.')
        return self.stream.write(data)
    def tell(self): return self.stream.tell()
    def seek(self,*args): return self.stream.seek(*args)
    def flush(self): return self.stream.flush()


def export_snapshot(store,destination):
    from .workflows import _lease
    destination=_destination(destination)
    if destination.is_relative_to(store.root):
        raise ValueError('Export outside the managed store; snapshots must not recursively include themselves.')
    with ExitStack() as locks:
        locks.enter_context(store.lock('.experiment.lock')); locks.enter_context(store.lock())
        jobs=sorted(p.name[len('workflow-'):-len('-0000.json')] for p in store.root.glob('workflow-*-0000.json'))
        if len(jobs)>128: raise ValueError('Snapshot supports at most 128 workflows.')
        lease_payloads={}
        for job in jobs:
            stream=locks.enter_context(_lease(store,job,create=False))
            # Windows byte-range locks forbid reads through a second handle.
            stream.seek(0)
            lease_payloads['workflow-'+job+'.lease']=stream.read(2)
        health=_check_health(store.root)
        paths=[]
        for path in sorted(store.root.iterdir()):
            if path.is_symlink() or not path.is_file():
                raise ValueError('Snapshot requires a flat store without symlinks or directories.')
            if path.name not in EXCLUDED:
                _limit(path.name); paths.append(path)
        if len(paths)>4096: raise ValueError('Snapshot file inventory exceeds 4096 members.')
        entries=[]; total=0
        # The temporary file is adjacent so final publication never crosses volumes.
        with tempfile.NamedTemporaryFile(dir=destination.parent,prefix='.snapshot-',suffix='.tmp',delete=False) as stream:
            temporary=Path(stream.name)
            try:
                with zipfile.ZipFile(_BoundedSink(stream),'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
                    for path in paths:
                        payload=lease_payloads[path.name] if path.name in lease_payloads else _read(path,_limit(path.name))
                        total+=len(payload)
                        if total>LIMIT: raise ValueError('Snapshot expanded content exceeds 32 MiB.')
                        archive.writestr(path.name,payload)
                        entries.append({'name':path.name,'bytes':len(payload),'sha256':_digest(payload)})
                    manifest={'kind':'digalpha_store_snapshot','schema_version':1,'engine_version':__version__,
                              'created_utc':datetime.now(timezone.utc).isoformat(),'entries':entries,
                              'entries_sha256':_digest(_canonical(entries)),'expanded_bytes':total,
                              'review_issues':health['issues'],'excluded_rebuildable_files':sorted(EXCLUDED)}
                    payload=_canonical(manifest)
                    if len(payload)>MANIFEST_LIMIT: raise ValueError('Snapshot manifest exceeds 1 MiB.')
                    archive.writestr('manifest.json',payload)
                stream.flush(); os.fsync(stream.fileno())
            except BaseException:
                stream.close(); temporary.unlink(missing_ok=True)
                raise
        try:
            inspect_snapshot(temporary)
            # Windows rename refuses an existing target. POSIX rename replaces
            # targets, so publish a no-clobber hard link on that platform.
            if os.name=='nt': temporary.rename(destination)
            else: os.link(temporary,destination)
        finally:
            temporary.unlink(missing_ok=True)
    return {'status':'exported','archive':str(destination),'archive_bytes':destination.stat().st_size,
            'archive_sha256':_digest(_read(destination,LIMIT)),'files':len(entries),'expanded_bytes':total,
            'source_files_deleted':0,'review_issue_count':len(health['issues']),
            'limitations':['Local snapshot integrity, not source authenticity. Raw market archives are not included.',
                           'No pruning or automatic deletion. Original research and all review-required artifacts remain.']}


def _open_manifest(archive):
    infos=archive.infolist()
    if not 1<=len(infos)<=4097 or len({i.filename.casefold() for i in infos})!=len(infos):
        raise ValueError('Duplicate or excessive snapshot members.')
    by_name={i.filename:i for i in infos}
    if 'manifest.json' not in by_name or by_name['manifest.json'].file_size>MANIFEST_LIMIT:
        raise ValueError('Missing or oversized snapshot manifest.')
    for info in infos:
        if info.is_dir() or info.flag_bits&1 or info.compress_type not in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED):
            raise ValueError('Unsupported snapshot member type.')
        if ((info.external_attr>>16)&0o170000) not in (0,0o100000):
            raise ValueError('Snapshot special files and symlinks are forbidden.')
        maximum=MANIFEST_LIMIT if info.filename=='manifest.json' else _limit(info.filename)
        if info.file_size>maximum:
            raise ValueError('Snapshot member exceeds its read limit.')
    with archive.open('manifest.json') as stream: payload=stream.read(MANIFEST_LIMIT+1)
    if len(payload)>MANIFEST_LIMIT: raise ValueError('Snapshot manifest exceeded its read limit.')
    manifest=strict_json_loads(payload)
    keys={'kind','schema_version','engine_version','created_utc','entries','entries_sha256','expanded_bytes','review_issues','excluded_rebuildable_files'}
    if (not isinstance(manifest,dict) or set(manifest)!=keys or manifest['kind']!='digalpha_store_snapshot'
            or type(manifest['schema_version']) is not int or manifest['schema_version']!=1
            or not isinstance(manifest['engine_version'],str) or not 1<=len(manifest['engine_version'])<=80
            or not isinstance(manifest['created_utc'],str)
            or not isinstance(manifest['review_issues'],list) or len(manifest['review_issues'])>8192
            or any(not isinstance(i,dict) or i.get('issue') not in REVIEW_ISSUES for i in manifest['review_issues'])
            or manifest['excluded_rebuildable_files']!=sorted(EXCLUDED)
            or not isinstance(manifest['entries'],list) or len(manifest['entries'])>4096):
        raise ValueError('Invalid snapshot manifest schema.')
    stamp=datetime.fromisoformat(manifest['created_utc'])
    if stamp.tzinfo is None or stamp.utcoffset().total_seconds()!=0:
        raise ValueError('Snapshot timestamp must be UTC.')
    entries=manifest['entries']; total=0; names=set()
    for entry in entries:
        if (not isinstance(entry,dict) or set(entry)!={'name','bytes','sha256'} or not isinstance(entry['name'],str)
                or type(entry['bytes']) is not int or not 0<=entry['bytes']<=_limit(entry['name'])
                or not isinstance(entry['sha256'],str) or not re.fullmatch('[0-9a-f]{64}',entry['sha256'])
                or entry['name'] in names):
            raise ValueError('Invalid snapshot manifest entry.')
        names.add(entry['name']); total+=entry['bytes']
    if (names!=set(by_name)-{'manifest.json'} or total>LIMIT or type(manifest['expanded_bytes']) is not int
            or total!=manifest['expanded_bytes'] or manifest['entries_sha256']!=_digest(_canonical(entries))):
        raise ValueError('Snapshot inventory/hash/expanded size mismatch.')
    return manifest,by_name


def _payload(archive,entry,info):
    if info.file_size!=entry['bytes']:
        raise ValueError('Snapshot member size does not match manifest.')
    with archive.open(info) as stream: payload=stream.read(entry['bytes']+1)
    if len(payload)!=entry['bytes'] or _digest(payload)!=entry['sha256']:
        raise ValueError('Snapshot member content does not match manifest.')
    return payload


def inspect_snapshot(path):
    path=Path(path); _read(path,LIMIT)
    try:
        with zipfile.ZipFile(path) as archive:
            manifest,infos=_open_manifest(archive)
            for entry in manifest['entries']: _payload(archive,entry,infos[entry['name']])
    except (zipfile.BadZipFile,EOFError,RuntimeError) as exc:
        raise ValueError('Invalid or corrupt snapshot archive.') from exc
    return {'status':'verified','files':len(manifest['entries']),'expanded_bytes':manifest['expanded_bytes'],
            'entries_sha256':manifest['entries_sha256'],'review_issues':manifest['review_issues']}


def restore_snapshot(path,destination):
    path=Path(path)
    if path.is_symlink(): raise ValueError('Snapshot input cannot be a symlink.')
    path=path.resolve(); destination=_destination(destination)
    verified=inspect_snapshot(path)
    if path.is_relative_to(destination): raise ValueError('Snapshot cannot be inside its restore target.')
    # Only a freshly owned staging directory is cleaned up on failure. Existing
    # stores are never overwritten, moved, merged or recursively removed.
    with tempfile.TemporaryDirectory(dir=destination.parent,prefix='.restore-') as temporary:
        staged=Path(temporary)/'store'; staged.mkdir()
        with zipfile.ZipFile(path) as archive:
            manifest,infos=_open_manifest(archive)
            if manifest['entries_sha256']!=verified['entries_sha256']:
                raise ValueError('Snapshot changed before restore.')
            for entry in manifest['entries']:
                payload=_payload(archive,entry,infos[entry['name']])
                with (staged/entry['name']).open('xb') as stream:
                    stream.write(payload); stream.flush(); os.fsync(stream.fileno())
        health=_check_health(staged)
        if health['issues']!=manifest['review_issues']:
            raise ValueError('Restored review state differs from the snapshot.')
        if destination.exists() or destination.is_symlink():
            raise ValueError('Restore target appeared during validation; nothing was overwritten.')
        staged.rename(destination)
    return {'status':'restored','destination':str(destination),**{k:verified[k] for k in ('files','expanded_bytes','entries_sha256')},
            'health':health,'original_store_modified':False,'network_calls':0}
