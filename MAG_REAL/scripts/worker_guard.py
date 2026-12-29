"""Restrict a fresh, trusted, single-thread worker after imports, before input.

Linux Landlock denies filesystem I/O and TCP bind/connect for this thread and
its descendants. Windows requires a capability-free primary AppContainer token.
"""

import ctypes as c
import os
import platform
import sys


def linux(readonly=(), writable=()):
    if platform.machine() not in ("x86_64", "aarch64"):
        raise RuntimeError("LANDLOCK_ARCH")
    libc = c.CDLL(None, use_errno=True)
    syscall = libc.syscall
    syscall.restype = c.c_long
    abi = syscall(444, None, 0, 1)
    if abi < 4:
        raise RuntimeError("LANDLOCK_ABI_4_REQUIRED")
    rights = (c.c_uint64 * 2)((1 << (16 if abi >= 5 else 15)) - 1, 3)
    fd = syscall(444, c.byref(rights), c.sizeof(rights), 0)
    if fd < 0:
        raise OSError(c.get_errno(), "LANDLOCK_CREATE")

    class PathRule(c.Structure):
        _pack_ = 1
        _fields_ = [("rights", c.c_uint64), ("fd", c.c_int)]

    try:
        for path in (*readonly, *writable):
            allowed = 4  # READ_FILE
            if os.path.isdir(path):
                allowed |= 8  # READ_DIR
            if path in writable:
                # Read, update, replace and delete regular files and directories.
                allowed |= 2 | 16 | 32 | 128 | 256 | 8192 | 16384
            descriptor = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = PathRule(allowed, descriptor)
                if syscall(445, fd, 1, c.byref(rule), 0):
                    raise OSError(c.get_errno(), "LANDLOCK_ADD")
            finally:
                os.close(descriptor)
        if libc.prctl(38, 1, 0, 0, 0) or syscall(446, fd, 0):
            raise OSError(c.get_errno(), "LANDLOCK_RESTRICT")
    finally:
        os.close(fd)
    return "landlock-" + str(abi)


def restrict(probes, readonly=(), writable=()):
    if sys.platform == "linux":
        if len(os.listdir("/proc/self/task")) != 1:
            raise RuntimeError("WORKER_NOT_SINGLE_THREADED")
        mode = linux(readonly, writable)
    elif os.name == "nt":
        from windows_isolation import verify_token
        mode = verify_token()
    else:
        raise RuntimeError("NO_WORKER_ISOLATION")
    if not probes:
        raise RuntimeError("PROBE_REQUIRED")
    for path in probes:
        try:
            with open(path, "rb"):
                pass
        except PermissionError:
            continue
        raise RuntimeError("WORKER_FILE_READABLE")
    return mode
