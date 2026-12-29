"""Inject Win32 return values into the production child creation path without launching a model."""

import ctypes as c
from pathlib import Path, PureWindowsPath
import json, os, sys, subprocess
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "MAG_REAL/scripts"))
import windows_isolation as w
from native_diagnostics import diagnostic, presence, cleanup


def reject(fn):
    try:
        fn()
    except RuntimeError:
        return
    raise AssertionError


def winerror(code):
    error = OSError("private-test-value")
    error.winerror = code
    return error


local = PureWindowsPath(r"C:\Профили\学生😀\AC")
system = PureWindowsPath(r"C:\Windows")
with patch.dict(
    os.environ, {"TEMP": "", "secret": "private-test-value", "PATH": "private-test-value"}, clear=True
):
    env = w.child_environment(system, system / "System32", local, local / "work")
    assert env["LOCALAPPDATA"] == str(local) and env["TEMP"] == str(local / "Temp") == env["TMP"]
    assert presence(os.environ)["TEMP"] == "empty" and presence(os.environ)["LOCALAPPDATA"] == "missing"
    assert presence({"LocalAppData": "ok"})["LOCALAPPDATA"] == "set"
    assert "private-test-value" not in repr(env)
    env["SystemRoot"] = env.pop("SYSTEMROOT")
    buf = w.environment_block(env)
    text = buf.raw.decode("utf-16-le")
    assert text.endswith("\0\0") and not text.endswith("\0\0\0")
    entries = text[:-2].split("\0")
    assert [r.split("=")[0] for r in entries] == sorted(k.upper() for k in env)
    assert "LOCALAPPDATA=" + str(local) in entries and "CUDA_VISIBLE_DEVICES=" in entries
    for invalid in ({"Path": "x"}, {"A=B": "x"}, {"A": "x\0y"}, {"TEMP": ""}):
        reject(lambda: w.environment_block(dict(env, **invalid)))
print(
    "PASS minimal parent, case-insensitive keys, empty optional values, duplicate/NUL rejection, UTF-16LE incl. surrogate pair"
)


def run(fail):
    state = dict(code=203)
    calls = []

    def api(lib, name, ret, args):
        def fn(*a):
            calls.append(name)
            if name == "InitializeProcThreadAttributeList" and a[0] is None:
                a[-1]._obj.value = 256
                state["code"] = 122
                return 0
            state["code"] = 203
            if name == "UpdateProcThreadAttribute":
                assert a[2] in (0x20009, 0x20002)
                if a[2] == 0x20009:
                    assert not a[3]._obj.count
                else:
                    assert list(a[3]._obj) == [7, 8, 9]
            if name == "CreateProcessW":
                assert a[4] == 1 and a[5] == 0x08080404 and a[6].raw == buf.raw
                assert a[8]._obj.flags == 0x100
                if fail:
                    return 0
                a[9]._obj.process = 42
                a[9]._obj.thread = 43
                a[9]._obj.pid = 44
            if name == "DeleteProcThreadAttributeList":
                state["code"] = 5
            return 1

        return fn

    process = SimpleNamespace(sid=5, job=SimpleNamespace(assign_handle=lambda h: calls.append(("job", h))))
    with (
        patch.object(w, "api", api),
        patch.object(c, "get_last_error", lambda: state["code"], create=True),
        patch.object(c, "WinError", winerror, create=True),
        patch.object(subprocess, "Handle", int, create=True),
    ):
        try:
            w.ContainerProcess._start(process, ["python.exe", "a.py"], local, env, [7, 8, 9])
        except OSError as exc:
            assert fail and exc.winerror == 203 and exc.operation == "CreateProcessW"
            assert state["code"] == 5
            cleanup(lambda: w.hresult(0x80070005, "DeleteAppContainerProfile"))
            d = diagnostic(exc, "process", "launch")
            assert (
                d["winerror"] == 203
                and d["cleanup"][0]["winerror"] == 5
                and "private-test-value" not in json.dumps(d)
            )
            assert not hasattr(process, "pid") and "ResumeThread" not in calls
        else:
            assert not fail and process.pid == 44 and calls.index(("job", 42)) < calls.index("ResumeThread")
        assert calls[-1] == "DeleteProcThreadAttributeList"


run(True)
run(False)
w.hresult(0, "ok")
try:
    w.hresult(-2147024693, "GetAppContainerFolderPath")
except OSError as exc:
    d = diagnostic(exc, "profile", "get")
    assert d["hresult"] == "0x800700CB" and d["winerror"] == 203
else:
    raise AssertionError
print(
    "PASS mocked CreateProcessW WinError 203 captured before cleanup, secondary HRESULT retained, successful BOOL ignores stale 203, suspended child assigned before resume. No Windows claim."
)
