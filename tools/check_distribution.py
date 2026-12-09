"""Offline wheel delivery gate; uses installed build tools, never creates a venv.

Run ``python -B tools/check_distribution.py`` to build/install/smoke-test a wheel
in a disposable directory outside the checkout. Run with ``--unit-tests`` for
the repository suite with Python network audit events denied. Dependency setup
is a separate CI step; this tool neither resolves nor downloads dependencies.

Python audit hooks are regression guards, not an operating-system sandbox.
"""
from __future__ import annotations

import argparse
import ast
import configparser
from email.parser import BytesParser
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
import tomllib
import unittest
import zipfile


NETWORK_EVENTS = frozenset({
    'socket.connect', 'socket.sendto', 'socket.sendmsg',
    'socket.getaddrinfo', 'socket.gethostbyname', 'socket.gethostbyaddr',
    'urllib.Request',
})

# Installed via PYTHONPATH into fresh child interpreters, including pip's build
# subprocesses. A caught attempt still fails at exit; silently swallowing the
# guard exception cannot make an import or CLI smoke check pass.
GUARD_SOURCE = '''import atexit, os, sys
# Windows Python 3.11 can execute the standard-library `ver` probe when pandas
# first asks platform.machine(). Prime only trusted stdlib OS metadata before
# the guard; package/dependency imports and commands remain fully guarded.
if os.name == 'nt':
    import platform
    platform.uname()
_network_events = frozenset(%r)
_mutations = frozenset({'os.mkdir', 'os.remove', 'os.rmdir', 'os.rename',
    'os.link', 'os.symlink', 'os.truncate', 'os.chmod', 'os.chown', 'os.utime'})
_readonly = os.environ.get('DIGALPHA_DIST_READ_ONLY') == '1'
_violations = []
def _audit(event, args):
    forbidden = event in _network_events
    if _readonly:
        forbidden = forbidden or event in _mutations or event in {'subprocess.Popen', 'socket.bind'}
        if event == 'open':
            mode = args[1] or ''
            flags = args[2] or 0
            forbidden = forbidden or any(c in mode for c in 'wax+') or bool(
                flags & (os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC))
    if forbidden:
        _violations.append(event)
        raise RuntimeError('Distribution audit denied: ' + event)
def _finish():
    if _violations:
        sys.stderr.write('Distribution audit violation(s): ' + ', '.join(_violations) + '\\n')
        sys.stderr.flush()
        os._exit(91)
sys.addaudithook(_audit)
sys._digalpha_distribution_guard = True
atexit.register(_finish)
''' % sorted(NETWORK_EVENTS)


def project_metadata(root: Path) -> dict:
    """Read version declarations without executing source package code."""
    config = tomllib.loads((root / 'pyproject.toml').read_text(encoding='utf-8'))
    project = config['project']
    tree = ast.parse((root / 'digalpha' / '__init__.py').read_text(encoding='utf-8'))
    versions = [node.value.value for node in tree.body if isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == '__version__' for t in node.targets)
                and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)]
    if project.get('name') != 'digalpha' or versions != [project.get('version')]:
        raise ValueError('Project and package version declarations must agree.')
    if project.get('scripts', {}).get('digalpha') != 'digalpha.cli:main':
        raise ValueError('The digalpha console entry point is missing or changed.')
    return {'name': project['name'], 'version': versions[0],
            'requires_python': project['requires-python']}


def verify_wheel(wheel: Path, expected: dict, catalog: bytes) -> dict:
    """Reject missing resources, inconsistent versions and unrelated payloads."""
    with zipfile.ZipFile(wheel) as archive:
        members = archive.infolist()
        names = [member.filename for member in members]
        if len(names) != len(set(names)) or sum(m.file_size for m in members) > 8*1024**2:
            raise ValueError('Duplicate or oversized wheel payload.')
        dist_info = {PurePosixPath(name).parts[0] for name in names if '.dist-info/' in name}
        if len(dist_info) != 1:
            raise ValueError('Expected one wheel metadata directory.')
        metadata_root = next(iter(dist_info))
        for member in members:
            path = PurePosixPath(member.filename)
            if (path.is_absolute() or '..' in path.parts or '\\' in member.filename
                    or not path.parts or path.parts[0] not in {'digalpha', metadata_root}
                    or stat.S_ISLNK(member.external_attr >> 16)):
                raise ValueError('Unexpected or unsafe wheel member: ' + member.filename)
        required = {'digalpha/__init__.py', 'digalpha/__main__.py', 'digalpha/catalog.json',
                    metadata_root+'/METADATA', metadata_root+'/entry_points.txt'}
        if not required.issubset(names):
            raise ValueError('Wheel is missing the module, catalog or entry point metadata.')
        metadata = BytesParser().parsebytes(archive.read(metadata_root+'/METADATA'))
        for field, value in (('Name', expected['name']), ('Version', expected['version']),
                             ('Requires-Python', expected['requires_python'])):
            if metadata.get_all(field) != [value]:
                raise ValueError('Wheel metadata mismatch: ' + field)
        entries = configparser.ConfigParser(interpolation=None)
        entries.read_string(archive.read(metadata_root+'/entry_points.txt').decode('utf-8'))
        if entries.get('console_scripts', 'digalpha', fallback=None) != 'digalpha.cli:main':
            raise ValueError('Wheel console entry point does not target digalpha.cli:main.')
        if archive.read('digalpha/catalog.json') != catalog:
            raise ValueError('Packaged catalog differs from the source resource.')
        return {'wheel_bytes': wheel.stat().st_size, 'wheel_members': len(names),
                'catalog_sha256': hashlib.sha256(catalog).hexdigest()}


def offline_environment(guard: Path, target: Path | None = None, *, readonly=False) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith('PIP_')}
    env.update({'PIP_NO_INDEX': '1', 'PIP_DISABLE_PIP_VERSION_CHECK': '1',
                'PIP_NO_CACHE_DIR': '1', 'PIP_CONFIG_FILE': os.devnull,
                'PYTHONPATH': os.pathsep.join(str(p) for p in (guard, target) if p is not None),
                'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1',
                'PYTHONIOENCODING': 'utf-8', 'PYTHONUTF8': '1',
                'DIGALPHA_DIST_READ_ONLY': '1' if readonly else '0'})
    return env


def _run(arguments: list[str], *, cwd: Path, env: dict, timeout=180) -> str:
    result = subprocess.run([sys.executable, '-B', *arguments], cwd=cwd, env=env,
                            capture_output=True, text=True, encoding='utf-8', timeout=timeout)
    if result.returncode:
        raise RuntimeError('Delivery check subprocess failed (' + str(result.returncode) + '):\n'
                           + result.stderr[-4000:] + '\n' + result.stdout[-2000:])
    return result.stdout


def _manifest(directory: Path) -> dict:
    return {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in directory.rglob('*') if p.is_file()}


def check_distribution(root: Path) -> dict:
    root = root.resolve()
    expected = project_metadata(root)
    catalog = (root/'digalpha'/'catalog.json').read_bytes()
    if len(catalog) > 2*1024**2:
        raise ValueError('Catalog exceeds the resource size limit.')
    # Build outputs and installation never touch the checkout or current Python
    # environment. TemporaryDirectory only removes the directory it created.
    with tempfile.TemporaryDirectory(prefix='digalpha-distribution-') as temporary:
        temporary_root = Path(temporary).resolve()
        if temporary_root.is_relative_to(root):
            raise ValueError('Set the system temporary directory outside the checkout for this check.')
        staging, wheelhouse, target, work, guard = [temporary_root/name for name in
                                                   ('source', 'wheels', 'installed', 'work', 'guard')]
        for path in (staging, wheelhouse, target, work, guard):
            path.mkdir()
        package_files = list((root/'digalpha').rglob('*'))
        if any(p.is_symlink() for p in package_files) or sum(p.stat().st_size for p in package_files if p.is_file()) > 8*1024**2:
            raise ValueError('Refusing a symlinked or oversized package source tree.')
        shutil.copytree(root/'digalpha', staging/'digalpha',
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
        for name in ('pyproject.toml', 'README.md', 'LICENSE', 'LICENSE.txt', 'LICENSE.md'):
            source = root/name
            if source.exists():
                if source.is_symlink() or source.stat().st_size > 2*1024**2:
                    raise ValueError('Unexpected build metadata file: ' + name)
                shutil.copy2(source, staging/name)
        (guard/'sitecustomize.py').write_text(GUARD_SOURCE, encoding='utf-8')
        environment = offline_environment(guard)
        _run(['-m', 'pip', 'wheel', '--no-build-isolation', '--no-deps', '--no-index',
              '--no-cache-dir', '--wheel-dir', str(wheelhouse), str(staging)], cwd=work, env=environment)
        wheels = list(wheelhouse.glob('*.whl'))
        if len(wheels) != 1:
            raise ValueError('Expected exactly one built wheel.')
        wheel_info = verify_wheel(wheels[0], expected, catalog)
        _run(['-m', 'pip', 'install', '--no-deps', '--no-index', '--no-cache-dir', '--no-compile',
              '--target', str(target), str(wheels[0])], cwd=work, env=environment)
        baseline = _manifest(target)
        environment = offline_environment(guard, target, readonly=True)
        probe = '''import hashlib, importlib.metadata, importlib.resources, json, pathlib, sys
import digalpha
target = pathlib.Path(sys.argv[1]).resolve()
assert getattr(sys, '_digalpha_distribution_guard', False), 'Audit guard did not load'
assert pathlib.Path(digalpha.__file__).resolve().is_relative_to(target), 'Imported checkout instead of installed wheel'
distribution = importlib.metadata.distribution('digalpha')
assert pathlib.Path(distribution.locate_file('')).resolve() == target, 'Metadata came from another installation'
resource = importlib.resources.files('digalpha').joinpath('catalog.json').read_bytes()
print(json.dumps({'version':digalpha.__version__, 'metadata_version':distribution.version,
 'catalog_sha256':hashlib.sha256(resource).hexdigest(), 'guard_loaded':True,
 'import_from_installed_target':True}))
'''
        imported = json.loads(_run(['-c', probe, str(target)], cwd=work, env=environment))
        if (imported['version'] != expected['version'] or imported['metadata_version'] != expected['version']
                or imported['catalog_sha256'] != wheel_info['catalog_sha256']):
            raise ValueError('Installed import/resource/version disagrees with the built wheel.')
        help_output = _run(['-m', 'digalpha', '--help'], cwd=work, env=environment)
        if 'usage:' not in help_output or 'catalog' not in help_output:
            raise ValueError('Installed module did not expose the expected help interface.')
        installed_catalog = json.loads(_run(['-m', 'digalpha', 'catalog'], cwd=work, env=environment))
        if installed_catalog != json.loads(catalog):
            raise ValueError('Installed catalog command did not return the packaged resource.')
        feeds=json.loads(_run(['-m','digalpha','research-feeds'],cwd=work,env=environment))
        if set(feeds['feeds'])!={'nber_ap','nber_cf','fed_feds'} or feeds['automatic_scheduling_enabled']:
            raise ValueError('Installed research feed registry differs from the offline contract.')
        if _manifest(target) != baseline or any(work.iterdir()):
            raise ValueError('Import/help/catalog modified the installation or working directory.')
        # Exercise the installed package as a complete offline application.
        # Research writes are confined to this disposable working directory.
        config=work/'workflow.toml'
        environment=offline_environment(guard,target,readonly=False)
        store=work/'research'
        def cli(*args):
            return json.loads(_run(['-m','digalpha',*map(str,args)],cwd=work,env=environment))
        operations=cli('operations')
        empty_store=work/'not-created-by-storage-query'
        storage=cli('--store',empty_store,'storage')
        if storage['store_exists'] or storage['used_bytes']!=0 or empty_store.exists():
            raise ValueError('Storage query created or misreported an absent store.')
        collection_status=cli('--store',empty_store,'research-status')
        if collection_status['collection']['limit_bytes']!=2*1024**2 or collection_status['collection']['used_bytes']!=0 or empty_store.exists():
            raise ValueError('Collection status query created or misreported an absent store.')
        store.mkdir()
        draft=cli('--store',store,'research-review-template','--source-type','catalog',
                  '--source','us_calendar_seasonality','--operation','synthetic_seasonality')
        if _manifest(store): raise ValueError('Installed review template mutated the research store.')
        for key in draft['decision']:
            if key not in {'status','data_status'}: draft['decision'][key]='Installation engineering fixture; not an original-paper approval.'
        draft['decision'].update(status='reviewed',data_status='synthetic',evidence_url='https://example.org/install-test')
        draft_path=work/'review-draft.json'; draft_path.write_text(json.dumps(draft),encoding='utf-8')
        review=cli('--store',store,'research-review-submit',draft_path)
        before_plan=_manifest(store)
        if cli('--store',store,'research-review-submit',draft_path)['new_files']!=0:
            raise ValueError('Installed repeated review submission appended another record.')
        config.write_text(_run(['-m','digalpha','--store',str(store),'research-review-plan',review['file']],cwd=work,env=environment),encoding='utf-8')
        index=cli('--store',store,'research-reviews')
        if _manifest(store)!=before_plan or index['entries'][0]['execution_status']!='ready':
            raise ValueError('Installed review planning mutated storage or failed readiness.')
        workflow=cli('--store',store,'workflow',config)
        prior=_manifest(store)
        resumed=cli('--store',store,'workflow',config,'--resume',workflow['job_id'])
        if workflow['status']!='completed' or resumed['reused_completed_steps']!=2 or _manifest(store)!=prior:
            raise ValueError('Installed workflow completion or idempotent resume failed.')
        if cli('--store',store,'doctor')['status']!='healthy':
            raise ValueError('Installed workflow store failed health verification.')
        before_inbox=_manifest(store)
        inbox=cli('--store',store,'research-inbox')
        if inbox['total_unique_papers']!=0 or inbox['network_calls']!=0 or _manifest(store)!=before_inbox:
            raise ValueError('Installed offline research inbox mutated storage or invented paper metadata.')
        snapshot=work/'snapshot.zip'; restored=work/'restored'
        cli('--store',store,'snapshot-export',snapshot)
        restored_result=cli('snapshot-restore',snapshot,restored)
        if restored_result['health']['status']!='healthy':
            raise ValueError('Installed snapshot restoration failed health verification.')
        if cli('--store',restored,'workflow-status',workflow['job_id'])['status']!='completed':
            raise ValueError('Installed restored workflow receipt is not valid.')
        if cli('--store',restored,'research-reviews')!=index:
            raise ValueError('Installed snapshot did not preserve reviewed protocol readiness.')
        china_probe='''import json, pathlib
import numpy as np
import pandas as pd
from digalpha.china_data import ChinaInputs
from digalpha.china_amplitude import run_china_amplitude
from digalpha.storage import BoundedStore
from digalpha.report import save_report
from digalpha.library import build_library
from digalpha.library_cache import build_library_cached
rng=np.random.default_rng(829); n,m=18,60
months=pd.period_range('2019-01',periods=n,freq='M')
dates=[{'signal':str(p.end_time.date()),'entry':str((p+1).start_time.date()),'exit':str((p+2).start_time.date())} for p in months]
features=rng.uniform(.01,.05,(n,m,4)); shape=(n,m)
inputs=ChinaInputs(dates,[f'SH{600000+i}' for i in range(m)],features,np.ones(shape,bool),rng.normal(.01,.05,shape),
                   np.zeros(shape,bool),np.zeros(shape,bool),
                   {'size':rng.uniform(1e5,1e7,shape),'industry':np.tile(np.arange(m)%5+1,(n,1)),'restricted':np.zeros(shape)},
                   {'provider':'synthetic','research_domain':'synthetic'},{'synthetic':True})
record=run_china_amplitude(inputs,99); record['universe']='csi500'
assert record['data_kind']=='synthetic' and not record['quality']['promotion_allowed']
store=BoundedStore(pathlib.Path('china-engineering')); save_report(store,record)
cards={'sources':[],'factors':[]}; full=build_library(store,cards); cached=build_library_cached(store,cards)
assert full=={k:v for k,v in cached.items() if k!='cache_stats'}
assert full['entry_count']==4 and full['evidence_count']==12
assert {e['namespace'] for e in full['entries']}=={'synthetic.cn.csi500.amplitude'}
from digalpha.china_execution import run_china_execution
event_shape=(n+1,m); price=np.exp(np.arange(n+1)[:,None]*.01)*np.linspace(10,20,m)[None,:]
inputs.execution={'dates':[d['entry'] for d in dates]+[dates[-1]['exit']],
 'open':price,'restriction':np.zeros(event_shape),'confirmed_suspension':np.zeros(event_shape,bool),
 'last_close':price*.999,'last_close_age':np.ones(event_shape,dtype=int),'gap_code':np.zeros(event_shape,dtype=np.int8),
 'alternative_quote_present':None,'status_evidence':'Synthetic installed fixture only.'}
inputs.audit['missing_feature_symbols']=[]
executed=run_china_execution(inputs,99); executed['universe']='csi500'; save_report(store,executed)
assert executed['signal_sha256']==record['signal_sha256']
for group in executed['books'].values():
 for book in group.values():
  assert book['terminal_held_count']==0 and abs(np.prod(1+np.array(book['returns']))-book['terminal_nav'])<1e-10
full=build_library(store,cards); cached=build_library_cached(store,cards)
assert full=={k:v for k,v in cached.items() if k!='cache_stats'}
assert full['entry_count']==8 and full['evidence_count']==48
from digalpha.china_price_integrity import transition_findings
findings,_=transition_findings([7.4140768051,1],[.7829014063,.1057082415],[0,np.nan])
assert len(findings)==1 and findings[0]['reason']=='normalization_reset_signature'
legacy={**record,'data_kind':'cn_equity_monthly_research_proxy',
 'data_identity':{'research_domain':'cn_equity','archive':{'sha256':'f'*64}}}
save_report(store,legacy)
full=build_library(store,cards); cached=build_library_cached(store,cards)
assert full=={k:v for k,v in cached.items() if k!='cache_stats'}
assert full['outcome_counts']['input_integrity_unverified']==12
from digalpha.china_basis import classify_returns,bridge_candidate
codes,_,_=classify_returns([10,10.5],[1,1.1],[np.nan,(10.5/1.1)/10-1])
assert codes.tolist()==[2]
reference=np.array([18,20,22,24,26,28],float); source=reference/2; source[3:]/=12
candidate=bridge_candidate(source,reference,3)
assert candidate['status']=='candidate_only' and abs(candidate['post_segment_multiplier']-12)<1e-12
assert not candidate['application_allowed']
from digalpha.china_quote_contract import quote_return_checks,adjustment_checks,quote_range_checks
direction,implied,_=quote_return_checks([10,5,5.5],[0,.1,np.nan])
assert direction['neither_raw_match']==1 and np.allclose(implied,[2,1])
adjustments,_,_,_,_=adjustment_checks(implied,[1,1,1],[False,False])
assert adjustments['ordinary_disagreements']==1
quote_ranges,_,_,_=quote_range_checks([10,5,5.5],[5.1,5.1,5.6],[4.9,4.9,5.4],[1,1,1])
assert quote_ranges['outside_declared_daily_range']==1
from digalpha.china_vwap import native_features,compound_native,protocol as native_protocol
low=np.arange(1,21,dtype=float); high=low*1.02; volume=np.ones(20); r=np.full(20,.01)
scale=np.r_[np.ones(10),np.full(10,.002)]
assert np.allclose(native_features(high,low,volume,r),native_features(high*scale,low*scale,volume,r))
assert abs(compound_native([0,.1,-.05])-.045)<1e-12
assert np.isnan(compound_native([.1,np.nan,.1]))
assert 'cash-dividend' in native_protocol(99)['cash_dividends']
from digalpha.china_complete_case import protocol as complete_protocol,group_observation
observed=group_observation(np.full(10,.1),np.r_[np.full(9,.02),np.nan],np.r_[np.ones(9,bool),False],complete_protocol(99),True)
assert abs(observed['mean']-.02)<1e-12 and abs(observed['missing_weight']-.1)<1e-12
from digalpha.china_attribution import fit_model,decompose
f=np.random.default_rng(45).normal(size=(60,4)); size=np.exp(np.linspace(1,3,60)); industry=np.arange(60)%3+1
status,fit=fit_model(f,size,industry,.01*np.sin(np.arange(60)), 'size_industry_styles')
assert status['status']=='fitted'
piece=decompose(np.r_[np.full(10,.1),np.zeros(40),np.full(10,-.1)],.01*np.sin(np.arange(60)),fit)
assert abs(piece['raw_spread']-piece['modeled_spread']-piece['residual_spread'])<1e-12
from digalpha.china_stability import series_stability
dates=['2019-10-31','2019-11-30','2019-12-31','2020-01-31','2020-02-29']
stability=series_stability(dates,dates,[.01,-.02,.03,.04,-.10])
assert abs(stability['mean']+.008)<1e-12
assert abs(stability['omit_top3_absolute_months_including_ties']['mean']+.005)<1e-12
assert stability['annual'][0]['partial_calendar_year'] and stability['annual'][0]['leave_year_out_months']==2
print(json.dumps({'status':'passed','scope':'synthetic_installed_signal_execution_and_source_contracts_only','months':n,'execution_scenarios':15,'legacy_metrics_blocked':True,'basis_candidate_not_applied':True,'quote_contract_conflict_detected':True}))
'''
        china=json.loads(_run(['-c',china_probe],cwd=work,env=environment))
        if china['status']!='passed': raise ValueError('Installed Chinese factor engineering check failed.')
        for command in ('china-data-audit','china-price-audit','china-basis-audit','china-quote-audit','china-vwap-study','china-vwap-replay','china-complete-study','china-complete-replay','china-attribution','china-attribution-replay','china-stability','china-stability-replay','china-amplitude-study','china-amplitude-replay','china-gap-audit','china-execution-study','china-execution-replay'):
            _run(['-m','digalpha',command,'--help'],cwd=work,env=environment)
        if _manifest(target)!=baseline:
            raise ValueError('Research commands changed the installed package.')
        result = {'status':'passed', 'project':expected, **wheel_info, **imported,
                  'python':platform.python_version(), 'platform':platform.system(),
                  'build_tools':{name:importlib.metadata.version(name) for name in ('pip','setuptools','wheel')},
                  'commands_verified':['python -m digalpha --help','python -m digalpha catalog',
                                       'python -m digalpha research-feeds','python -m digalpha research-inbox',
                                       'research-review-template','research-review-submit','research-review-plan','research-reviews'],
                  'installed_workflow_steps':len(workflow['completed_steps']),
                  'installed_operations':sorted(operations),
                  'installed_resume_unchanged':True,'installed_snapshot_roundtrip':True,
                  'installed_storage_query_readonly':True,
                  'installed_collection_status_readonly':True,
                  'installed_review_workflow_bound':True,'installed_review_snapshot_roundtrip':True,
                  'installed_china_factor_check':china,
                  'catalog_cards':len(installed_catalog['factors']),
                  'network_attempts':0, 'import_cli_write_attempts':0,
                  'checkout_used_for_import':False, 'dependencies_downloaded':False,
                  'isolated_installation':'temporary --target; existing runtime dependencies reused, no venv',
                  'guard_scope':'Python network/file-mutation audit events; not an OS sandbox',
                  'guard_bootstrap':'Windows standard-library platform metadata is primed before guard activation; project/dependency imports remain guarded.',
                  'temporary_artifacts_cleaned':True}
    return result


def run_unit_tests(root: Path, pattern='test*.py') -> bool:
    root = root.resolve()
    sys.path.insert(0, str(root))
    violations = []
    def deny_network(event, args):
        if event in NETWORK_EVENTS:
            violations.append(event)
            raise RuntimeError('Unit-test network access denied: ' + event)
    sys.addaudithook(deny_network)
    suite = unittest.defaultTestLoader.discover(str(root/'tests'), pattern=pattern)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if violations:
        print('Network attempts during unit tests: '+', '.join(violations), file=sys.stderr)
    return result.wasSuccessful() and not violations


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--unit-tests', action='store_true')
    parser.add_argument('--pattern', default='test*.py')
    args = parser.parse_args(argv)
    if args.unit_tests:
        return 0 if run_unit_tests(args.source_root, args.pattern) else 1
    print(json.dumps(check_distribution(args.source_root), ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
