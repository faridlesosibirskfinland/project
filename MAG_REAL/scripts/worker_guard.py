"""Restrict a fresh, trusted, single-thread worker after imports, before input.

Linux Landlock denies filesystem I/O and TCP bind/connect for this thread and
its descendants. Windows impersonation restricts the current thread only. It
is a preflight mechanism, insufficient for admitting arbitrary native libraries.
"""

import ctypes as c
import os
import platform
import sys
import uuid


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


def windows_thread():
    from ctypes import wintypes as w

    kernel = c.WinDLL("kernel32", use_last_error=True)
    api = c.WinDLL("advapi32", use_last_error=True)
    ptr = c.c_void_p

    class Restriction(c.Structure):
        _fields_ = [("sid", ptr), ("attrs", w.DWORD)]

    def checked(name, types, *args):
        fn = getattr(api, name)
        fn.argtypes = types
        fn.restype = w.BOOL
        if not fn(*args):
            raise c.WinError(c.get_last_error())

    token, restricted, impersonation, sid = ptr(), ptr(), ptr(), ptr()
    try:
        checked("OpenProcessToken", [ptr, w.DWORD, ptr], ptr(-1), 0xA, c.byref(token))
        name = "S-1-5-21-" + "-".join(str(int.from_bytes(uuid.uuid4().bytes[:4], "little")) for _ in range(4))
        checked("ConvertStringSidToSidW", [w.LPCWSTR, ptr], name, c.byref(sid))
        item = Restriction(sid, 0)
        checked(
            "CreateRestrictedToken",
            [ptr, w.DWORD, w.DWORD, ptr, w.DWORD, ptr, w.DWORD, ptr, ptr],
            token,
            1,
            0,
            None,
            0,
            None,
            1,
            c.byref(item),
            c.byref(restricted),
        )
        checked("DuplicateToken", [ptr, c.c_int, ptr], restricted, 2, c.byref(impersonation))
        checked("SetThreadToken", [ptr, ptr], None, impersonation)
    finally:
        for handle in (impersonation, restricted, token):
            if handle:
                kernel.CloseHandle(handle)
        if sid:
            kernel.LocalFree(sid)
    return "restricted-thread"


def restrict(probes, readonly=(), writable=()):
    if sys.platform == "linux":
        if len(os.listdir("/proc/self/task")) != 1:
            raise RuntimeError("WORKER_NOT_SINGLE_THREADED")
        mode = linux(readonly, writable)
    elif os.name == "nt" and not readonly and not writable:
        mode = windows_thread()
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
