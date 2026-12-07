"""Read-only disk accounting without decoding reports or creating a store."""
import heapq
from pathlib import Path
import stat

MIB = 1024 ** 2
LIMIT = 32 * MIB
RAW_SUFFIXES = {'.csv', '.tsv', '.zip', '.parquet', '.feather', '.h5', '.hdf5', '.npy', '.npz'}
CATEGORIES = ('research_json', 'research_html', 'experiment_plans', 'workflow_records',
              'index_cache', 'index_page', 'locks', 'pending', 'llm_ledger', 'raw_file_candidates', 'other')


def _category(relative):
    if relative.suffix.lower() in RAW_SUFFIXES:
        return 'raw_file_candidates'
    if len(relative.parts) != 1:
        return 'other'
    name = relative.name
    if name.startswith('run-') and relative.suffix in {'.json', '.html'}:
        return 'research_json' if relative.suffix == '.json' else 'research_html'
    if name.startswith('plan-') and relative.suffix == '.json': return 'experiment_plans'
    if name.startswith(('workflow-', 'cancel-')): return 'workflow_records'
    if name == 'library-cache.json': return 'index_cache'
    if name == 'library.html': return 'index_page'
    if name in {'.write.lease', '.experiment.lease', '.write.lock', '.experiment.lock','.research-poll.lease'}: return 'locks'
    if name.startswith(('.pending-', '.usage-')): return 'pending'
    if name == 'llm_usage.json': return 'llm_ledger'
    return 'other'


def _reject_link(path):
    if path.is_symlink() or getattr(path, 'is_junction', lambda: False)():
        raise ValueError('Storage accounting refuses symlinks and directory junctions.')
    try:
        attributes=getattr(path.lstat(),'st_file_attributes',0)
    except FileNotFoundError:
        return
    # Python 3.11 has no Path.is_junction(), but exposes Windows reparse flags.
    if attributes & getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',0):
        raise ValueError('Storage accounting refuses Windows reparse points.')


def inspect_storage(root, limit_bytes=LIMIT):
    if type(limit_bytes) is not int or not 1 <= limit_bytes <= LIMIT:
        raise ValueError('Storage accounting limit must be 1..32 MiB.')
    root = Path(root)
    _reject_link(root)
    exists = root.exists()
    if exists and not root.is_dir(): raise ValueError('Storage root must be a directory.')
    root = root.resolve()
    categories = {name: {'files': 0, 'bytes': 0} for name in CATEGORIES}
    largest = []
    # Keep only ten filenames for display; never read file contents.
    if exists:
        for path in root.rglob('*'):
            _reject_link(path)
            info = path.stat(follow_symlinks=False)
            if stat.S_ISDIR(info.st_mode): continue
            if not stat.S_ISREG(info.st_mode): raise ValueError('Storage accounting requires ordinary files.')
            relative = path.relative_to(root)
            category = categories[_category(relative)]
            category['files'] += 1; category['bytes'] += info.st_size
            item = (info.st_size, relative.as_posix())
            if len(largest) < 10: heapq.heappush(largest, item)
            elif item > largest[0]: heapq.heapreplace(largest, item)
    total = sum(item['bytes'] for item in categories.values())
    remaining = max(0, limit_bytes-total)
    raw = categories['raw_file_candidates']
    return {'schema_version': 1, 'root': str(root), 'store_exists': exists,
            'status': 'over_budget' if total > limit_bytes else 'at_budget' if total == limit_bytes else 'within_budget',
            'used_bytes': total, 'limit_bytes': limit_bytes, 'remaining_bytes': remaining,
            'used_mib': total/MIB, 'limit_mib': limit_bytes/MIB, 'remaining_mib': remaining/MIB,
            'percent_used': 100*total/limit_bytes, 'file_count': sum(item['files'] for item in categories.values()),
            'categories': categories, 'largest_files': [{'file': name, 'bytes': size} for size, name in sorted(largest, reverse=True)],
            'raw_cache_bytes': raw['bytes'], 'raw_data_persisted': bool(raw['files']),
            'raw_detection': 'Filename suffix candidates only; JSON reports may contain compact monthly input traces. Not content inspection.',
            'rebuildable_index_bytes': categories['index_cache']['bytes']+categories['index_page']['bytes'],
            'scope': 'Selected research directory only; excludes source checkout, Git, Python installation and process RAM.',
            'consistency': 'Point-in-time file metadata scan; stop concurrent writers for a stable inventory.',
            'mutations': 0, 'file_contents_read': 0,
            'retention': 'No deletion or pruning. Export preserves originals and does not free this directory.'}
