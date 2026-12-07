"""RSS collection quota, including legacy views, with bounded classification reads."""
import re
from pathlib import Path

from .integrity import read_bounded_json
from .storage_audit import _reject_link

LIMIT=2*1024**2
STATE_NAME='research-poll-state.json'
STATE_LIMIT=8192
RESERVE=2*STATE_LIMIT
KINDS={'research_feed_delta','research_inbox','research_feed_poll_failure'}


class CollectionBudgetError(ValueError): pass


def collection_usage(root):
    root=Path(root); _reject_link(root)
    if not root.exists(): return {'used_bytes':0,'limit_bytes':LIMIT,'remaining_bytes':LIMIT,'files':0}
    if not root.is_dir(): raise ValueError('Collection quota requires an ordinary directory.')
    selected=set()
    for path in root.iterdir():
        _reject_link(path)
        if not path.is_file(): continue
        if path.name==STATE_NAME or path.name.startswith(('feed-','run-feed-','review-','.pending-')):
            selected.add(path)
        elif path.name.startswith('run-') and path.suffix=='.html' and not path.with_suffix('.json').is_file():
            selected.add(path)  # Unclassified partial reports consume quota conservatively.
        elif path.name.startswith('run-') and path.suffix=='.json':
            # All current writers put kind first. Read only a small prefix of
            # unrelated numerical reports; fall back for reordered legacy JSON.
            with path.open('rb') as stream: prefix=stream.read(256)
            match=re.match(rb'\s*\{\s*"kind"\s*:\s*"([a-zA-Z0-9_]+)"\s*[,}]',prefix)
            kind=match[1].decode() if match else read_bounded_json(path)[0].get('kind')
            if isinstance(kind,str) and kind in KINDS:
                selected.add(path)
                companion=path.with_suffix('.html'); _reject_link(companion)
                if companion.is_file(): selected.add(companion)
    used=sum(path.stat().st_size for path in selected)
    return {'used_bytes':used,'limit_bytes':LIMIT,'remaining_bytes':max(0,LIMIT-used),'files':len(selected)}


def require_collection_space(store,added_bytes,*,status_update=False):
    """Caller must own the store write lock for publication."""
    reserve=0 if status_update else RESERVE
    usage=collection_usage(store.root)
    if usage['used_bytes']+added_bytes+reserve>LIMIT:
        raise CollectionBudgetError('2 MiB RSS collection budget reached; old records retained. See research-status.')
    if store.usage_bytes()+added_bytes+reserve>store.max_bytes:
        raise CollectionBudgetError('32 MiB research storage budget cannot cover collection and status reserve.')
    return usage
