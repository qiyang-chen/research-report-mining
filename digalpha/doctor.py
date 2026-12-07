"""Read-only local integrity inventory; never repairs or deletes research evidence."""
from pathlib import Path
from types import SimpleNamespace

from .integrity import read_bounded_json, validate_artifact_name
from .filelocks import kernel_lock


def inspect_store(root, max_bytes=32*1024**2):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError('Doctor requires an existing ordinary research directory.')
    issues, bytes_used, files_checked, reports_checked = [], 0, 0, 0
    locks = {}
    report_admissions = []
    review_bindings=[]
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            issues.append({'file': str(path.relative_to(root)), 'issue': 'symlink'}); continue
        if not path.is_file():
            continue
        files_checked += 1
        bytes_used += path.stat().st_size
        if path.name in {'.write.lease', '.experiment.lease','.research-poll.lease'}:
            if path.stat().st_size != 0:
                issues.append({'file': path.name, 'issue': 'invalid_kernel_lock_file'})
            else:
                try:
                    with kernel_lock(path):
                        locks[path.name] = 'idle'
                except RuntimeError:
                    locks[path.name] = 'held'
                except (OSError, ValueError) as exc:
                    issues.append({'file': path.name, 'issue': 'lock_probe_failed', 'detail': str(exc)[:240]})
        if path.name.startswith('.pending'):
            issues.append({'file': path.name, 'issue': 'uncommitted_temporary_artifact'})
        if path.name.startswith('cancel-') and path.suffix=='.json':
            try:
                from .workflow_control import cancellation_request
                identifier=path.stem[len('cancel-'):]
                cancellation_request(SimpleNamespace(root=root),identifier)
                if not (root/('workflow-'+identifier+'-0000.json')).is_file():
                    raise ValueError('Cancellation request has no workflow plan.')
            except (ValueError,OSError) as exc:
                issues.append({'file':path.name,'issue':'invalid_cancellation_request','detail':str(exc)[:240]})
        elif path.name in {'.write.lock', '.experiment.lock'}:
            issues.append({'file': path.name, 'issue': 'lock_present_liveness_not_inferred'})
        if path.name.startswith('run-') and path.suffix in {'.json', '.html'}:
            if not path.with_suffix('.html' if path.suffix == '.json' else '.json').is_file():
                issues.append({'file': path.name, 'issue': 'incomplete_report_pair'})
        if path.name.startswith(('run-', 'plan-', 'workflow-')) and path.suffix == '.json':
            try:
                validate_artifact_name(path.name)
                maximum = 128*1024 if path.name.startswith('plan-') else 64*1024 if path.name.startswith('workflow-') else 2*1024**2
                record, _ = read_bounded_json(path, maximum=maximum)
                if path.name.startswith('run-'):
                    reports_checked += 1
                    if record.get('run_id') != path.stem or not isinstance(record.get('kind'), str):
                        raise ValueError('Report identity/schema mismatch.')
                    if record['kind'] != 'factor_evidence_library':
                        report_admissions.append((path, {k:record[k] for k in ('workflow_context','artifact_publication') if k in record}))
                if path.name.startswith('plan-') and record.get('plan_id') != path.stem:
                    raise ValueError('Plan identity mismatch.')
                if path.name.startswith('workflow-') and record.get('event')=='planned':
                    config=record.get('payload',{}).get('config',{})
                    if 'research_review' in config: review_bindings.append(config)
            except (ValueError, OSError) as exc:
                issues.append({'file': path.name, 'issue': 'invalid_json_artifact', 'detail': str(exc)[:240]})
    if bytes_used > max_bytes:
        issues.append({'issue': 'storage_budget_exceeded'})
    workflow_integrity = None
    try:
        from .evidence import EvidenceGate
        gate = EvidenceGate(SimpleNamespace(root=root))
        workflow_integrity = gate.summary()
        for path, record in report_admissions:
            admitted, reason = gate.admission(path, record)
            if not admitted:
                issues.append({'file':path.name, 'issue':'report_not_admitted', 'reason':reason})
    except (ValueError, OSError, TypeError, KeyError) as exc:
        issues.append({'issue': 'workflow_receipt_invalid', 'detail': str(exc)[:240]})
    feed_integrity = None
    if any(root.glob('run-feed-*')) or any(root.glob('feed-*.json')):
        try:
            from .research_inbox import feed_history
            states, stats = feed_history(SimpleNamespace(root=root))
            feed_integrity = {'delta_files':stats['delta_files'],'quarantined_files':stats['quarantined_files'],
                              'unique_papers':len({key for state in states.values() for key in state['entries']})}
        except (ValueError,OSError,TypeError,KeyError) as exc:
            issues.append({'issue':'research_feed_history_invalid','detail':str(exc)[:240]})
    review_integrity=None
    try:
        from .research_reviews import review_history
        records,heads=review_history(SimpleNamespace(root=root))
        for config in review_bindings:
            record=records.get(config['research_review'])
            if record is None or record['plan'] is None or record['plan']['configuration']!={k:v for k,v in config.items() if k!='research_review'}:
                raise ValueError('Workflow review binding is missing or inconsistent.')
        review_integrity={'records':len(records),'reviewed_sources':len(heads)}
    except (ValueError,OSError,TypeError,KeyError) as exc:
        issues.append({'issue':'research_review_history_invalid','detail':str(exc)[:240]})
    collection=None
    try:
        from .research_budget import collection_usage
        from .research_polling import read_poll_state
        collection=collection_usage(root)
        read_poll_state(root)
        if collection['used_bytes']>collection['limit_bytes']: issues.append({'issue':'research_collection_budget_exceeded'})
    except (ValueError,OSError) as exc:
        issues.append({'issue':'research_collection_status_invalid','detail':str(exc)[:240]})
    return {'kind': 'local_store_health', 'status': 'healthy' if not issues else 'needs_attention',
        'files_checked': files_checked, 'reports_checked': reports_checked, 'storage_bytes': bytes_used,
        'storage_limit_bytes': max_bytes, 'issues': issues, 'network_calls': 0, 'mutations': 0,
        'kernel_locks': locks, 'workflow_integrity': workflow_integrity, 'research_feed_integrity':feed_integrity,'research_collection':collection,
        'research_review_integrity':review_integrity,
        'limitations': ['Structure and local workflow receipts only; numerical replay and source authenticity are separate checks.',
                       'Lock probes describe that instant only; inspect a quiescent store for a stable inventory.',
                       'A lock or incomplete artifact does not prove the owning process is stopped. No automatic cleanup occurs.']}
