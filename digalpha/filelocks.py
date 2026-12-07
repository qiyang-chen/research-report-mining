"""Local kernel locks, released on process death; lock files are never unlinked."""
from contextlib import contextmanager
import errno
import os
from pathlib import Path
import stat


@contextmanager
def kernel_lock(path, *, create=False):
    """Acquire nonblocking exclusive ownership without PID/time heuristics.

    A zero-byte file is sufficient: Windows can lock a range beyond EOF. Never
    truncate or unlink it, which would let two processes lock different inodes.
    Local Windows/POSIX filesystems only; no network-filesystem guarantee.
    """
    path = Path(path)
    if path.is_symlink():
        raise ValueError('Kernel lock must not be a symlink.')
    flags = os.O_RDWR | (os.O_CREAT if create else 0) | getattr(os, 'O_NOFOLLOW', 0)
    fd = os.open(path, flags, 0o600)
    acquired = False
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError('Kernel lock must be an ordinary file.')
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            elif os.name == 'posix':
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                raise RuntimeError('Unsupported kernel-lock platform.')
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise RuntimeError('Kernel lock is held by another process: ' + path.name) from None
            raise
        acquired = True
        yield
    finally:
        try:
            if acquired:
                os.lseek(fd, 0, os.SEEK_SET)
                if os.name == 'nt':
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
