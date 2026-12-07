"""Executable acceptance for the declared local Windows research profile.

No skip flags: each gate must pass. All archive/restore and repeated-job outputs
are disposable; only the small final acceptance report is saved in --store.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from tools.check_distribution import NETWORK_EVENTS,check_distribution
from digalpha import __version__
from digalpha.doctor import inspect_store
from digalpha.factors import catalog
from digalpha.integrity import read_bounded_json
from digalpha.library import build_library
from digalpha.library_cache import build_library_cached
from digalpha.library_benchmark import _research_manifest,library_digest
from digalpha.network import network_policy
from digalpha.performance import implementation_digest
from digalpha.replay import replay_report
from digalpha.report import save_report
from digalpha.snapshots import export_snapshot,restore_snapshot,EXCLUDED
from digalpha.storage import BoundedStore
from digalpha.workflows import run_workflow

GATES=('environment','unit_tests','installed_distribution','registered_research','live_store','restore_replay','soak','immutability')


def source_fingerprint(root):
    paths=[*root.joinpath('digalpha').glob('*.py'),*root.joinpath('tests').glob('*.py'),
           *root.joinpath('tools').glob('*.py'),*root.joinpath('examples/workflows').glob('*.toml'),
           root/'digalpha/catalog.json',root/'pyproject.toml',root/'release-profile.json']
    digest=hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode()); digest.update(b'\0'); digest.update(path.read_bytes())
    return digest.hexdigest()


def validate_profile(value):
    keys={'schema_version','profile','runtime','storage_limit_bytes','minimum_soak_jobs','restoration_replays','scope','excluded_certifications'}
    if (not isinstance(value,dict) or set(value)!=keys or type(value['schema_version']) is not int or value['schema_version']!=1
            or value['profile']!='windows_single_machine_monthly_research_v1'
            or type(value['storage_limit_bytes']) is not int or value['storage_limit_bytes']!=32*1024**2
            or type(value['minimum_soak_jobs']) is not int or not 64<=value['minimum_soak_jobs']<=96
            or not isinstance(value['runtime'],dict) or set(value['runtime'])!={'platform','python','numpy','pandas'}
            or value['runtime'].get('platform')!='Windows'
            or any(not isinstance(x,str) or not 1<=len(x)<=80 for x in value['runtime'].values())
            or not isinstance(value['restoration_replays'],list) or not 1<=len(value['restoration_replays'])<=8
            or any(not isinstance(x,str) or not re.fullmatch(r'run-\d{8}T\d{6}Z-[0-9a-f]{8}\.json',x) for x in value['restoration_replays'])
            or len(set(value['restoration_replays']))!=len(value['restoration_replays'])
            or not isinstance(value['scope'],str) or not value['scope'].strip()
            or not isinstance(value['excluded_certifications'],list)
            or any(not isinstance(x,str) or not x.strip() for x in value['excluded_certifications'])):
        raise ValueError('Invalid bounded release acceptance profile.')
    return value


def environment_gate(profile):
    import numpy,pandas
    actual={'platform':platform.system(),'python':platform.python_version(),'numpy':numpy.__version__,'pandas':pandas.__version__}
    if actual!=profile['runtime']:
        raise ValueError('Runtime differs from the declared acceptance environment: '+json.dumps(actual))
    return actual


def unit_gate():
    result=subprocess.run([sys.executable,'-B',str(ROOT/'tools/check_distribution.py'),'--unit-tests'],
                          cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=600)
    output=result.stdout+result.stderr
    if result.returncode!=0:
        raise ValueError('Offline test suite failed: '+'\n'.join(output.splitlines()[-30:]))
    match=re.search(r'Ran (\d+) tests in ([\d.]+)s',output)
    if match is None or int(match[1])<1 or not re.search(r'^OK$',output,re.M):
        raise ValueError('Missing successful unit-test runner evidence.')
    return {'tests':int(match[1]),'seconds':float(match[2]),'return_code':result.returncode,
            'transcript_sha256':hashlib.sha256(output.encode()).hexdigest()}


def live_store_gate(store):
    health=inspect_store(store.root)
    if health['status']!='healthy': raise ValueError('Live store needs operator attention: '+json.dumps(health['issues']))
    full=build_library(store,catalog()); cached=build_library_cached(store,catalog())
    if library_digest(full)!=library_digest(cached) or full['quarantined_reports']:
        raise ValueError('Full/cache evidence parity or admission check failed.')
    return {'health':health,'library_sha256':library_digest(full),'entries':full['entry_count'],
            'evidence':full['evidence_count'],'quarantined':len(full['quarantined_reports'])}


def scientific_equal(left,right):
    """Compare complete scientific payloads; numeric tolerance never excuses missing fields."""
    if isinstance(left,dict) and isinstance(right,dict):
        if set(left)!=set(right): raise ValueError('Scientific payload field set changed.')
        return sum(scientific_equal(left[k],right[k]) for k in left)
    if isinstance(left,list) and isinstance(right,list):
        if len(left)!=len(right): raise ValueError('Scientific payload array length changed.')
        return sum(scientific_equal(a,b) for a,b in zip(left,right))
    if type(left) in (int,float) and type(right) in (int,float):
        if not math.isclose(left,right,rel_tol=1e-10,abs_tol=1e-12):
            raise ValueError('Scientific payload numeric value changed.')
        return 1
    if type(left)!=type(right) or left!=right: raise ValueError('Scientific payload value/type changed.')
    return 1


def coverage_phase_counts(record, step):
    months=record['evaluation_months']
    if not isinstance(months,list) or not 24<=len(months)<=2400:
        raise ValueError('Evaluation months must be a bounded monthly calendar, not a count.')
    expected_months=[f'{2017+i//12:04d}-{i%12+1:02d}' for i in range(len(months))]
    if months!=expected_months:
        raise ValueError('Evaluation calendar must be continuous from 2017-01.')
    evaluation=len(months)
    expected=({'historical':600,'bridge':36,'evaluation':evaluation} if step=='size' else
              {'input_prehistory':312,'development_targets':324,'evaluation':evaluation} if step=='controls' else
              {'calibration':312,'bridge':324,'evaluation':evaluation})
    audit=record['coverage_audit']
    if (type(audit['schema_version']) is not int or audit['schema_version']!=2
            or audit['phase_months']!=expected
            or any(type(v) is not int for v in audit['phase_months'].values())
            or type(audit['input_months']) is not int or sum(expected.values())!=audit['input_months']
            or type(audit['evaluation_months']) is not int or audit['evaluation_months']!=evaluation):
        raise ValueError('Coverage labels/counts differ from this study\'s actual scientific phases.')
    return expected


def research_workflow_gate(store):
    references={'mixture':'run-20261201T210925Z-bda1c4ba.json','size':'run-20261201T213946Z-e5508584.json',
                'hedge':'run-20261201T215734Z-d9d261cd.json','controls':'run-20261201T221906Z-cd05db09.json'}
    config=ROOT/'examples/workflows/monthly-research.toml'
    result=run_workflow(store,config)
    before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in store.root.iterdir() if p.is_file()}
    again=run_workflow(store,config,resume=result['job_id'])
    if again['reused_completed_steps']!=8 or before!={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in store.root.iterdir() if p.is_file()}:
        raise ValueError('Registered real-input workflow resume changed artifacts or repeated work.')
    operational={'experiment_plan','data_identity','engine_version','implementation_sha256','runtime','run_id','created_utc',
                 'catalog_snapshot','input_reference','workflow_context','research_contract','coverage_audit',
                 'artifact_publication','is_new_market_validation','flags'}
    leaves={}; phase_counts={}
    for step,filename in references.items():
        baseline,_=read_bounded_json(store.root/filename)
        new,_=read_bounded_json(store.root/result['outputs'][step][0]['file'])
        leaves[step]=scientific_equal({k:v for k,v in baseline.items() if k not in operational},
                                     {k:v for k,v in new.items() if k not in operational})
        if new['coverage_audit']['status']!='passed' or new['data_identity']['download_bytes']!=0:
            raise ValueError('Registered study missed coverage or offline-input guarantees.')
        phase_counts[step]=coverage_phase_counts(new,step)
    return {'job_id':result['job_id'],'completed_steps':result['completed_steps'],'outputs':result['outputs'],
            'reused_steps':again['reused_completed_steps'],'resume_new_or_changed_files':0,
            'scientific_values_compared':leaves,'legacy_numerical_outputs_unchanged':True,
            'coverage_phase_months':phase_counts,
            'is_new_market_validation':False}


def restore_gate(store,profile):
    before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in store.root.iterdir() if p.name not in EXCLUDED}
    source_library=library_digest(build_library(store,catalog()))
    with tempfile.TemporaryDirectory(prefix='digalpha-release-restore-') as temporary:
        root=Path(temporary); exported=export_snapshot(store,root/'snapshot.zip')
        restored=restore_snapshot(root/'snapshot.zip',root/'restored')
        target=BoundedStore(root/'restored')
        after={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in target.root.iterdir() if p.name not in EXCLUDED}
        if before!=after or library_digest(build_library(target,catalog()))!=source_library:
            raise ValueError('Restored artifacts or evidence index differ from source.')
        replays={name:replay_report(target.root/name) for name in profile['restoration_replays']}
        if any(r.get('network_calls')!=0 for r in replays.values()):
            raise ValueError('Restored numerical verification must stay offline.')
        archive_bytes=exported['archive_bytes']
        entry_digest=restored['entries_sha256']
    return {'files_verified':len(before),'archive_bytes':archive_bytes,'entries_sha256':entry_digest,
            'restored_library_identical':True,'replays':replays,'temporary_archive_and_restored_store_cleaned':True}


def soak_gate(count):
    if type(count) is not int or not 1<=count<=96: raise ValueError('Soak count must be 1..96.')
    with tempfile.TemporaryDirectory(prefix='digalpha-release-soak-') as temporary:
        root=Path(temporary); store=BoundedStore(root/'store'); config=root/'bootstrap.toml'
        config.write_text((ROOT/'examples/workflows/synthetic-seasonality.toml').read_text(encoding='utf-8'),encoding='utf-8')
        bootstrap=run_workflow(store,config)
        source=bootstrap['outputs']['study'][0]['file']
        audit=root/'audit.toml'; audit.write_text('schema_version=1\nname="repeated independent numerical audit"\n'
                                               '[[steps]]\nid="verify"\noperation="verify_study"\ninput_file="'+source+'"\n')
        signature=None; durations=[]
        for _ in range(count):
            start=time.perf_counter(); job=run_workflow(store,audit); durations.append(time.perf_counter()-start)
            record,_=read_bounded_json(store.root/job['outputs']['verify'][0]['file'])
            actual={k:record[k] for k in ('status','metric_groups_verified','monthly_book_rows_verified',
                                         'paired_intervals_verified','target_rows_reconstructed','source_report_sha256')}
            if signature is None: signature=actual
            elif actual!=signature: raise ValueError('Repeated numerical audit changed results.')
        health=inspect_store(store.root)
        if health['status']!='healthy' or health['storage_bytes']>32*1024**2:
            raise ValueError('Repeated jobs failed storage or receipt health.')
        import numpy as np
        result={'jobs':count,'bootstrap_jobs':1,'all_numerical_audits_identical':True,'per_job_seconds_median':float(np.median(durations)),
                'per_job_seconds_max':max(durations),'final_store_bytes':health['storage_bytes'],
                'verified_workflows':health['workflow_integrity']['workflow_jobs_checked'],
                'scope':'Sequential real computation in a temporary store; not a claim of hours/days of uptime or power-loss durability.'}
    return {**result,'temporary_artifacts_cleaned':True}


def acceptance_status(gates):
    return 'passed' if set(gates)==set(GATES) and all(gates[k].get('status')=='passed' for k in GATES) else 'failed'


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store',type=Path,default=ROOT/'.digalpha')
    args=parser.parse_args(argv)
    if not args.store.is_dir(): raise ValueError('Acceptance requires an existing study store.')
    profile=validate_profile(read_bounded_json(ROOT/'release-profile.json',maximum=16384)[0])
    store=BoundedStore(args.store); original=_research_manifest(store); fingerprint=source_fingerprint(ROOT)
    implementation=implementation_digest(); checks={}; violations=[]
    def deny_network(event,args):
        if event in NETWORK_EVENTS:
            violations.append(event); raise RuntimeError('Acceptance network access forbidden: '+event)
    sys.addaudithook(deny_network)
    def gate(name,operation):
        start=time.perf_counter()
        try:
            detail=operation(); checks[name]={'status':'passed','seconds':time.perf_counter()-start,'detail':detail}
            print(json.dumps({'gate':name,'status':'passed','seconds':checks[name]['seconds']}),flush=True)
        except Exception as exc:
            checks[name]={'status':'failed','seconds':time.perf_counter()-start,'error_type':type(exc).__name__,'error':str(exc)[:4000]}
            raise
    try:
        with network_policy():
            gate('environment',lambda:environment_gate(profile))
            gate('unit_tests',unit_gate)
            gate('installed_distribution',lambda:check_distribution(ROOT))
            gate('registered_research',lambda:research_workflow_gate(store))
            accepted_manifest=_research_manifest(store)
            gate('live_store',lambda:live_store_gate(store))
            gate('restore_replay',lambda:restore_gate(store,profile))
            gate('soak',lambda:soak_gate(profile['minimum_soak_jobs']))
            def immutable():
                current=_research_manifest(store)
                if (source_fingerprint(ROOT)!=fingerprint or current!=accepted_manifest
                        or any(current.get(k)!=v for k,v in original.items()) or violations):
                    raise ValueError('Source/research changed during acceptance or network was attempted.')
                return {'preexisting_research_artifacts_unchanged':len(original),
                        'registered_workflow_artifacts_unchanged':len(accepted_manifest)-len(original),
                        'acceptance_sources_sha256':fingerprint,'network_attempts':0}
            gate('immutability',immutable)
    except Exception as exc:
        print(json.dumps({'acceptance_interrupted_by':type(exc).__name__,'message':str(exc)[:500]}),flush=True)
    for name in GATES: checks.setdefault(name,{'status':'not_run'})
    status=acceptance_status(checks)
    record={'kind':'single_machine_release_acceptance','status':status,'engine_version':__version__,
            'implementation_sha256':implementation,'acceptance_sources_sha256':fingerprint,
            'profile':profile,'gates':checks,'is_new_market_validation':False,
            'limitations':profile['excluded_certifications']}
    paths=save_report(store,record)
    print(json.dumps({'status':status,**paths},ensure_ascii=False),flush=True)
    return 0 if status=='passed' else 2


if __name__=='__main__': raise SystemExit(main())
