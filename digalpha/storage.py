"""Bounded research storage; immutable experiments and replaceable derived index artifacts."""

import json
import os
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from .integrity import validate_artifact_name
from .filelocks import kernel_lock


class BoundedStore:
    def __init__(self, root: Path, max_bytes: int = 32 * 1024**2):
        if root.is_symlink():
            raise ValueError("Storage root must not be a symlink.")
        self.root = root.resolve()
        self.max_bytes = max_bytes
        self.root.mkdir(parents=True, exist_ok=True)

    def usage_bytes(self) -> int:
        total = 0
        for path in self.root.rglob("*"):
            if path.is_symlink():
                raise ValueError("Symlinks are not allowed inside managed storage.")
            if path.is_file():
                total += path.stat().st_size
        return total

    @contextmanager
    def lock(self, name=".write.lock"):
        if name not in {".write.lock", ".experiment.lock", ".research-poll.lock"}:
            raise ValueError("Unknown managed lock name.")
        # Preserve legacy sentinel files for manual inspection. Never guess
        # liveness from their age or silently break an older process's lock.
        legacy = self.root / name
        def reject_legacy():
            if legacy.exists() or legacy.is_symlink():
                raise RuntimeError(f'Legacy {name} requires operator inspection; do not mix writer versions.')
        reject_legacy()
        with kernel_lock(self.root / name.replace('.lock', '.lease'), create=True):
            reject_legacy()
            yield

    def write_bundle(self, artifacts: dict[str, str], *, collection=False):
        """Refuse over-budget writes before creating any artifact. Keep all past runs."""
        for name in artifacts:
            validate_artifact_name(name)
        if len({name.casefold() for name in artifacts}) != len(artifacts):
            raise ValueError('Artifact names collide on a case-insensitive filesystem.')
        encoded = {name: text.encode("utf-8") for name, text in artifacts.items()}
        with self.lock():
            if collection:
                from .research_budget import require_collection_space
                require_collection_space(self,sum(map(len,encoded.values())))
            if self.usage_bytes() + sum(map(len, encoded.values())) > self.max_bytes:
                raise ValueError("32 MiB research storage budget reached. Export/archive records explicitly before continuing.")
            for name in encoded:
                if Path(name).name != name or not name or name.startswith(".") or (self.root / name).exists():
                    raise ValueError("Artifact must have a new, plain filename.")
            staged = []
            try:
                # Stage every payload before publishing any. Publication remains
                # per-file: workflow receipts, not a JSON alone, mark completion.
                for name, content in encoded.items():
                    target = self.root / name
                    temp = self.root / f".pending-{uuid4().hex}"
                    staged.append((temp, target))
                    with temp.open('xb') as stream:
                        stream.write(content)
                        stream.flush()
                        os.fsync(stream.fileno())
                for temp, target in staged:
                    temp.replace(target)
            finally:
                for temp, _ in staged:
                    temp.unlink(missing_ok=True)

    def reserve_llm_call(self, day: str, daily_limit: int = 3):
        """Reserve before networking; failed calls still count, preventing retry storms."""
        path = self.root / "llm_usage.json"
        with self.lock():
            self.usage_bytes()  # Validate managed paths before reading the ledger.
            if path.exists() and path.stat().st_size > 16_384:
                raise ValueError("Unexpected oversized LLM usage ledger.")
            usage = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            if usage.get("day") == day and usage.get("calls", 0) >= daily_limit:
                raise ValueError("LLM daily call budget exhausted (3 requests per UTC day).")
            calls = usage.get("calls", 0) if usage.get("day") == day else 0
            data = json.dumps({"day": day, "calls": calls + 1}).encode()
            if self.usage_bytes() + len(data) > self.max_bytes:
                raise ValueError("Storage budget exhausted; API call was not made.")
            temporary = self.root / f".usage-{uuid4().hex}"
            try:
                temporary.write_bytes(data)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)

    def replace_derived(self, name: str, content: str, *, optional=False):
        """Replace only rebuildable index artifacts; immutable research files stay append-only.

        Reserve transient old+new bytes before writing, not just the final net size.
        Optional caches may be skipped at budget, but requested views report failure.
        """
        from .research_budget import STATE_NAME,STATE_LIMIT,require_collection_space
        if name not in {'library-cache.json', 'library.html', STATE_NAME}:
            raise ValueError('Only the reserved library cache or current view may be replaced.')
        encoded = content.encode('utf-8')
        if len(encoded) > (STATE_LIMIT if name==STATE_NAME else 2 * 1024**2):
            if optional:
                return {'status': 'skipped_oversized', 'bytes_written': 0}
            raise ValueError('Derived index artifact exceeds 2 MiB.')
        with self.lock():
            usage = self.usage_bytes()
            if name==STATE_NAME: require_collection_space(self,len(encoded),status_update=True)
            path = self.root / name
            if path.exists():
                if not path.is_file() or path.is_symlink():
                    raise ValueError('Derived index path must be an ordinary file.')
                with path.open('rb') as existing:
                    old = existing.read(2 * 1024**2 + 1)
                if old == encoded:
                    return {'status': 'unchanged', 'bytes_written': 0}
            if usage + len(encoded) > self.max_bytes:
                if optional:
                    return {'status': 'skipped_budget', 'bytes_written': 0}
                raise ValueError('Storage budget cannot cover the old and replacement view during atomic update.')
            temporary = self.root / ('.pending-derived-' + uuid4().hex)
            try:
                with temporary.open('xb') as stream:
                    stream.write(encoded)
                    stream.flush()
                    os.fsync(stream.fileno())
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        return {'status': 'updated', 'bytes_written': len(encoded)}
