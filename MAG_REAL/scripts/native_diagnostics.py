"""Small, path-free diagnostics for the supervisor and its Windows worker."""

from contextlib import contextmanager
import os
import re
import sys
import traceback
from pathlib import Path
from boot import now

KEYS = ("SYSTEMROOT", "WINDIR", "LOCALAPPDATA", "TEMP", "TMP", "USERPROFILE", "PATH")


def presence(env):
    values = {k.upper(): v for k, v in env.items()}
    return {k: "missing" if k not in values else "set" if values[k] else "empty" for k in KEYS}


def frame_id(text):
    return text if re.fullmatch(r"[a-zA-Z0-9_.<>-]{1,80}", text) else "unknown"


def failure(exc, phase, operation):
    win = getattr(exc, "winerror", None)
    hr = getattr(exc, "hresult", None)
    if hr is not None and hr >> 16 == 0x8007:
        win = hr & 65535
    kind = type(exc).__name__
    message = {
        203: "Windows не нашла параметр окружения",
        5: "Windows отказала в доступе",
        2: "Файл не найден",
        3: "Каталог не найден",
        87: "Windows отклонила параметр вызова",
        122: "Недостаточный размер буфера",
        1816: "Недостаточно квоты",
    }.get(win, "Ошибка операции")
    if type(exc) is RuntimeError and re.fullmatch(r"[A-Z][A-Z_0-9]{2,80}", str(exc)):
        message = str(exc)
    frames = [
        dict(file=frame_id(Path(f.f_code.co_filename).name), function=frame_id(f.f_code.co_name), line=n)
        for f, n in traceback.walk_tb(exc.__traceback__)
    ]
    result = dict(
        at=now(),
        phase=phase,
        operation=getattr(exc, "operation", operation),
        type=kind,
        description=message,
        winerror=win,
        errno=getattr(exc, "errno", None),
        hresult=None if hr is None else f"0x{hr:08X}",
        exit_code=getattr(exc, "returncode", None),
        traceback=frames[-12:],
        variables=presence(os.environ),
    )
    if hasattr(exc, "child"):
        result["child"] = exc.child
    if hasattr(exc, "child_env"):
        result["child_variables"] = exc.child_env
    return result


def diagnostic(exc, phase, operation):
    item = getattr(exc, "diagnostic", None)
    if item is None:
        item = exc.diagnostic = failure(exc, phase, operation)
    return item


@contextmanager
def step(phase, operation):
    try:
        yield
    except Exception as exc:
        diagnostic(exc, phase, operation)
        raise


def cleanup(fn, *args):
    """Call from finally. A secondary failure must not replace the original."""
    primary = sys.exc_info()[1]
    try:
        fn(*args)
    except Exception as exc:
        if primary is None:
            raise
        diagnostic(primary, "worker", "unwind").setdefault("cleanup", []).append(
            diagnostic(exc, "cleanup", fn.__name__)
        )


def reason(item):
    key = item.get("hresult") or item.get("winerror") or item.get("type")
    return f"{item['phase']} / {item['operation']} ({key}) — {item['description']}"


@contextmanager
def temporary(**kwargs):
    import tempfile

    folder = tempfile.TemporaryDirectory(**kwargs)
    try:
        yield folder.name
    finally:
        cleanup(folder.cleanup)
