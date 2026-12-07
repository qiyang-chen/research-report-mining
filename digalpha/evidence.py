"""Receipt-gated library admission; uncommitted outputs remain on disk."""
import re

EVENT_NAME = re.compile(r'workflow-([0-9a-f]{16})-\d{4}\.json')


class EvidenceGate:
    """Verify saved receipts once per index build, including on cache hits.

    This detects corruption against local receipts, not a malicious writer who
    can rewrite the entire store. Legacy paired reports remain explicitly
    unattested. A broken workflow log fails the scan instead of losing history.
    """
    def __init__(self, store):
        from .workflows import _events, _state, _verify_commits
        self.root = store.root
        self.committed = {}
        verified_references = {}
        self.jobs = set()
        for path in sorted(store.root.glob('workflow-*.json')):
            match = EVENT_NAME.fullmatch(path.name)
            if not match:
                raise ValueError('Invalid workflow event filename in evidence store.')
            self.jobs.add(match[1])
        if len(self.jobs) > 128:
            raise ValueError('Evidence index supports at most 128 local workflow jobs.')
        for job in sorted(self.jobs):
            events, _ = _events(store, job)
            plan, commits, _, _, _ = _state(events)
            _verify_commits(store, commits, job_id=job, implementation_sha256=plan['implementation_sha256'],
                            verified_references=verified_references)
            for step_id, commit in commits.items():
                filename = commit['artifacts'][0]['file']
                if filename in self.committed:
                    raise ValueError('An artifact has multiple workflow commit owners.')
                context = {'job_id': job, 'step_id': step_id, 'attempt': commit['attempt'],
                           'implementation_sha256': plan['implementation_sha256']}
                self.committed[filename] = context

    def admission(self, path, record):
        publication = record.get('artifact_publication')
        if 'artifact_publication' in record and (not isinstance(publication, dict)
                or set(publication) != {'schema_version', 'mode'}
                or type(publication['schema_version']) is not int or publication['schema_version'] != 1
                or publication['mode'] not in ('workflow', 'standalone')):
            return False, 'invalid_publication_metadata'
        companion = path.with_suffix('.html')
        if (companion.is_symlink() or not companion.is_file()
                or not 0 < companion.stat().st_size <= 2*1024**2):
            return False, 'missing_or_invalid_report_pair'
        if path.name in self.committed:
            if record.get('workflow_context') != self.committed[path.name]:
                raise ValueError('Cached workflow context disagrees with its receipt.')
            return True, 'workflow_commit_verified'
        if 'workflow_context' in record or (publication is not None and publication['mode'] == 'workflow'):
            return False, 'workflow_output_not_committed'
        if publication is not None:
            return True, 'standalone_pair_without_workflow_receipt'
        return True, 'legacy_pair_without_workflow_receipt'

    def summary(self):
        return {'workflow_jobs_checked': len(self.jobs), 'committed_reports_checked': len(self.committed),
                'legacy_policy': 'Paired legacy reports stay visible without retroactive workflow certification.',
                'scope': 'Local receipt consistency, not source authenticity or investment validation.'}
