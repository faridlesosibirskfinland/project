"""The caller owns the binary, read/write file until close. Never delete a live lock."""
import errno
import os

if os.name == 'nt':
    import msvcrt

    def lock_nowait(handle):
        # Locking beyond EOF is supported. Every contender uses exactly byte zero.
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            if (getattr(exc, 'winerror', None) == 33 or
                    exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK)):
                raise BlockingIOError(errno.EAGAIN, 'MAG lock busy') from exc
            raise
else:
    import fcntl

    def lock_nowait(handle):
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
