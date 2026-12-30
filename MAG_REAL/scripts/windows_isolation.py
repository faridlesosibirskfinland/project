"""One disposable AppContainer per fit. No capabilities or inherited data handles.

The supervisor and bundled interpreter are trusted. Never modify the source
tree ACL. Grant only the temporary staging tree to the new package SID.
"""

from contextlib import contextmanager, ExitStack
import ctypes as c
import os
from pathlib import Path
import shutil
import subprocess
import sys
from native_diagnostics import step, cleanup, temporary, presence, diagnostic
import uuid
from boot import need, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = c.c_void_p
D = c.c_uint32
S = c.c_size_t
W = c.c_wchar_p


def api(library, name, ret, args):
    fn = getattr(c.WinDLL(library, use_last_error=True), name)
    fn.argtypes = args
    fn.restype = ret
    return fn


def check(ok, operation):
    # A successful BOOL/HANDLE has no associated last-error contract.
    if not ok:
        code = c.get_last_error()
        error = c.WinError(code)
        error.operation = operation
        raise error


def hresult(value, operation):
    if value & 0x80000000:
        error = OSError(operation)
        error.hresult = value & 0xFFFFFFFF
        error.operation = operation
        raise error


def close_handle(handle):
    check(api("kernel32", "CloseHandle", D, [P])(handle), "CloseHandle")


def system_folder(function):
    buf = c.create_unicode_buffer(32768)
    length = api("kernel32", function, D, [W, D])(buf, len(buf))
    check(length, function)
    need(length < len(buf) and Path(buf.value).is_absolute(), "SYSTEM_DIRECTORY")
    return Path(buf.value)


def local_folder(text):
    folder = W()
    free = api("ole32", "CoTaskMemFree", None, [P])
    get = api("userenv", "GetAppContainerFolderPath", c.c_int32, [W, P])
    hresult(get(text, c.byref(folder)), "GetAppContainerFolderPath")
    try:
        need(bool(folder.value) and Path(folder.value).is_absolute(), "APPCONTAINER_LOCAL_FOLDER")
        return Path(folder.value)
    finally:
        free(folder)


def child_environment(system, binaries, local, scratch):
    # LocalAppData is supplied by the newly created profile, never by the parent.
    temp = str(local / "Temp")
    result = {
        k: "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    }
    result.update(
        SYSTEMROOT=str(system),
        WINDIR=str(system),
        PATH=str(binaries),
        LOCALAPPDATA=str(local),
        TEMP=temp,
        TMP=temp,
        TMPDIR=temp,
        HOME=str(scratch),
        USERPROFILE=str(scratch),
        SQLITE_TMPDIR=str(scratch),
        CUDA_VISIBLE_DEVICES="",
    )
    return result


def environment_block(env):
    values = {}
    for key, value in env.items():
        name = key.upper()
        need(
            key and key.isascii() and "=" not in key and "\0" not in key + value and name not in values,
            "INVALID_ENVIRONMENT_KEY",
        )
        values[name] = value
    need(
        all(values.get(k) for k in ("SYSTEMROOT", "PATH", "LOCALAPPDATA", "TMP", "TEMP")),
        "MISSING_CHILD_FOLDER",
    )
    # Explicit UTF-16LE bytes also handle non-BMP characters on 16-bit wchar_t.
    raw = "".join(k + "=" + values[k] + "\0" for k in sorted(values)) + "\0"
    return c.create_string_buffer(raw.encode("utf-16-le"), len(raw.encode("utf-16-le")))


def verify_token():
    """Check primary token, not the impersonation state of a single thread."""
    token = P()
    check(api("advapi32", "OpenProcessToken", D, [P, D, P])(P(-1), 8, c.byref(token)), "OpenProcessToken")
    try:
        value, length = D(), D()
        get = api("advapi32", "GetTokenInformation", D, [P, D, P, D, P])
        check(
            get(token, 29, c.byref(value), 4, c.byref(length)), "GetTokenInformation.IsAppContainer"
        )  # TokenIsAppContainer
        need(value.value == 1, "WORKER_NOT_APPCONTAINER")
        groups = c.create_string_buffer(4096)
        check(
            get(token, 30, groups, c.sizeof(groups), c.byref(length)), "GetTokenInformation.Capabilities"
        )  # TokenCapabilities
        need(D.from_buffer(groups).value == 0, "WORKER_UNEXPECTED_CAPABILITIES")
    finally:
        cleanup(close_handle, token)
    return "appcontainer-no-capabilities"


@contextmanager
def profile():
    name = "MAG.Worker." + uuid.uuid4().hex
    sid = P()
    create = api("userenv", "CreateAppContainerProfile", c.c_int32, [W, W, W, P, D, P])
    delete = api("userenv", "DeleteAppContainerProfile", c.c_int32, [W])
    result = create(name, name, "MAG isolated worker", None, 0, c.byref(sid))
    hresult(result, "CreateAppContainerProfile")
    try:
        text = W()
        check(
            api("advapi32", "ConvertSidToStringSidW", D, [P, P])(sid, c.byref(text)), "ConvertSidToStringSidW"
        )
        try:
            yield sid, text.value
        finally:
            api("kernel32", "LocalFree", P, [P])(text)
    finally:
        api("advapi32", "FreeSid", P, [P])(sid)
        cleanup(lambda: hresult(delete(name), "DeleteAppContainerProfile"))


class Startup(c.Structure):
    _fields_ = [
        ("size", D),
        ("reserved", P),
        ("desktop", P),
        ("title", P),
        ("window", D * 7),
        ("flags", D),
        ("show", c.c_uint16),
        ("cb", c.c_uint16),
        ("unused", P),
        ("stdin", P),
        ("stdout", P),
        ("stderr", P),
        ("attrs", P),
    ]


class Capabilities(c.Structure):
    _fields_ = [("sid", P), ("groups", P), ("count", D), ("reserved", D)]


class Information(c.Structure):
    _fields_ = [("process", P), ("thread", P), ("pid", D), ("tid", D)]


class ContainerProcess(subprocess.Popen):
    """Use CPython 3.13 pipe lifecycle. Process creation fails closed on ABI drift."""

    def _execute_child(
        self,
        args,
        executable,
        preexec_fn,
        close_fds,
        pass_fds,
        cwd,
        env,
        startupinfo,
        creationflags,
        shell,
        p2cread,
        p2cwrite,
        c2pread,
        c2pwrite,
        errread,
        errwrite,
        *unused,
    ):
        try:
            need(not shell and close_fds and not pass_fds and not creationflags, "CONTAINER_PROCESS_OPTIONS")
            need(sys.version_info[:2] == (3, 13) and c.sizeof(Startup) == 112, "CONTAINER_ABI")
            self._start(args, cwd, env, [int(h) for h in (p2cread, c2pwrite, errwrite)])
        finally:
            cleanup(self._close_pipe_fds, p2cread, p2cwrite, c2pread, c2pwrite, errread, errwrite)

    def _start(self, args, cwd, env, handles):
        init = api("kernel32", "InitializeProcThreadAttributeList", D, [P, D, D, P])
        update = api("kernel32", "UpdateProcThreadAttribute", D, [P, D, S, P, S, P, P])
        create = api("kernel32", "CreateProcessW", D, [W, W, P, P, D, D, P, W, P, P])
        length = S()
        sized = init(None, 2, 0, c.byref(length))
        if not sized:
            code = c.get_last_error()
            if code != 122:
                error = c.WinError(code)
                error.operation = "InitializeProcThreadAttributeList.size"
                raise error
        need(length.value > 0, "CONTAINER_ATTRIBUTE_SIZE")
        attrs = c.create_string_buffer(length.value)
        check(init(attrs, 2, 0, c.byref(length)), "InitializeProcThreadAttributeList")
        try:
            caps = Capabilities(self.sid, None, 0, 0)
            inherited = (P * 3)(*handles)
            for attribute, item in [(0x20009, caps), (0x20002, inherited)]:
                check(
                    update(attrs, 0, attribute, c.byref(item), c.sizeof(item), None, None),
                    "UpdateProcThreadAttribute." + ("capabilities" if attribute == 0x20009 else "handles"),
                )
            startup = Startup(
                size=c.sizeof(Startup),
                flags=0x100,
                stdin=handles[0],
                stdout=handles[1],
                stderr=handles[2],
                attrs=c.addressof(attrs),
            )
            info = Information()
            cmd = c.create_unicode_buffer(subprocess.list2cmdline(args))
            environment = environment_block(env)
            # CREATE_SUSPENDED, CREATE_UNICODE_ENVIRONMENT, EXTENDED_STARTUPINFO_PRESENT, CREATE_NO_WINDOW
            check(
                create(
                    args[0],
                    cmd,
                    None,
                    None,
                    1,
                    0x08080404,
                    environment,
                    str(cwd),
                    c.byref(startup),
                    c.byref(info),
                ),
                "CreateProcessW",
            )
            try:
                self.job.assign_handle(info.process)
                check(api("kernel32", "ResumeThread", D, [P])(info.thread) != 0xFFFFFFFF, "ResumeThread")
                self._handle = subprocess.Handle(info.process)
                self.pid = info.pid
                self._child_created = True
            except BaseException:
                cleanup(
                    lambda: check(
                        api("kernel32", "TerminateProcess", D, [P, D])(info.process, 1), "TerminateProcess"
                    )
                )
                cleanup(close_handle, info.process)
                raise
            finally:
                cleanup(close_handle, info.thread)
        finally:
            api("kernel32", "DeleteProcThreadAttributeList", None, [P])(attrs)


def checked_tree(folder):
    folder = Path(folder)
    need(folder.resolve() == folder and folder.is_dir() and not folder.is_symlink(), "WORK_TREE_PATH")
    for path in folder.rglob("*"):
        need(
            not path.is_symlink()
            and not getattr(path, "is_junction", lambda: False)()
            and path.resolve().is_relative_to(folder)
            and (path.is_dir() or path.is_file() and path.stat().st_nlink == 1),
            "WORK_TREE_LINK",
        )


def copy_inputs(request, base, scratch):
    """Copy only authorized training views and this run's mutable databases."""
    results = []
    for i, entry in enumerate(request.get("history", [])):
        src = Path(entry[0])
        dst = base / f"events{i}.sqlite"
        need(not src.is_symlink() and src.stat().st_nlink == 1, "WORK_INPUT_PATH")
        shutil.copyfile(src, dst)
        need(sha(dst) == entry[1]["file_sha256"], "WORK_INPUT_CHANGED")
        entry[0] = str(dst)
    if "writable" in request:
        origin = Path(request["root"])
        for src in map(Path, request["writable"]):
            checked_tree(src)
            dest = scratch / "state" / src.relative_to(origin)
            need(".." not in dest.parts and dest.resolve().is_relative_to(scratch), "WORK_TREE_TARGET")
            shutil.copytree(src, dest, copy_function=shutil.copyfile)
            results.append((dest, src))
        request["root"] = str(scratch / "state")
        request["writable"] = [str(a) for a, b in results]
    return results


def publish(results):
    for src, dst in results:
        checked_tree(src)
        checked_tree(dst)
        for file in sorted(src.rglob("*")):
            target = dst / file.relative_to(src)
            if file.is_dir():
                target.mkdir(exist_ok=True)
                continue
            need(file.suffix not in {".exe", ".dll", ".pyd", ".py"}, "WORK_EXECUTABLE_OUTPUT")
            temp = target.with_name(uuid.uuid4().hex + ".part")
            try:
                shutil.copyfile(file, temp)
                need(sha(temp) == sha(file), "WORK_COPY_FAILED")
                os.replace(temp, target)
            finally:
                temp.unlink(missing_ok=True)


@contextmanager
def isolated(script, work, env, request):
    args = [sys.executable, "-I", "-B", "-u", "-X", "utf8", str(script)]
    pipes = dict(stdin=subprocess.PIPE, stdout=subprocess.PIPE, close_fds=True)
    if os.name != "nt":
        with subprocess.Popen(args, cwd=work, env=env, **pipes) as proc:
            yield proc
        return
    from check_r01_windows import _WindowsJob

    with ExitStack() as stack:
        with step("profile", "CreateAppContainerProfile"):
            sid, sid_text = stack.enter_context(profile())
            local = local_folder(sid_text)
        with step("staging", "TemporaryDirectory"):
            tmp = stack.enter_context(temporary())
        base = Path(tmp).resolve()
        scratch = base / "work"
        scratch.mkdir()
        # Grant access before copying so children inherit only these local ACLs.
        system = system_folder("GetSystemWindowsDirectoryW")
        binaries = system_folder("GetSystemDirectoryW")
        for folder, options in (
            (base, ["/grant", "*" + sid_text + ":(OI)(CI)RX"]),
            (scratch, ["/grant", "*" + sid_text + ":(OI)(CI)M"]),
            (scratch, ["/setintegritylevel", "(OI)(CI)L"]),
        ):
            with step(
                "acl", "icacls." + ("scratch" if folder == scratch else "staging") + "." + options[0][1:]
            ):
                subprocess.run(
                    [str(binaries / "icacls.exe"), str(folder), *options],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=True,
                )
        with step("staging", "copy_runtime"):
            runtime = Path(sys.executable).parent.resolve()
            need(runtime.parent == ROOT / "MAG_REAL" and runtime.name.startswith("env313_"), "WORK_RUNTIME")
            checked_tree(runtime)
            selected = Path(script).name == "release_worker.py"

            def exclude(folder, names):
                if selected and Path(folder).name == "site-packages":
                    return [n for n in names if not n.startswith(("numpy", "scipy"))]
                return []

            shutil.copytree(runtime, base / "python", copy_function=shutil.copyfile, ignore=exclude)
            for relative in ("MAG_REAL/scripts", "MAG_Handoff/app", "checked/scripts"):
                target = base / relative
                target.mkdir(parents=True)
                for path in (ROOT / relative).iterdir():
                    if selected and (
                        relative != "MAG_REAL/scripts"
                        or path.name
                        not in {
                            "release_worker.py",
                            "native_diagnostics.py",
                            "worker_guard.py",
                            "windows_isolation.py",
                            "ranking_core.py",
                            "a3_ranking.py",
                            "ease_disk.py",
                            "r01_native_adapters.py",
                            "r01_graph_adapters.py",
                            "boot.py",
                        }
                    ):
                        continue
                    if path.suffix in (".py", ".json") and path.is_file() and not path.is_symlink():
                        shutil.copyfile(path, target / path.name)
            results = copy_inputs(request, base, scratch)
            args[0] = str(base / "python/python.exe")
            args[-1] = str(base / "MAG_REAL/scripts" / Path(script).name)
        minimal = child_environment(system, binaries, local, scratch)
        with step("job", "CreateJobObjectW"):
            job = _WindowsJob(worker=True)
        try:
            proc = ContainerProcess.__new__(ContainerProcess)
            proc.job, proc.sid = job, sid
            try:
                proc.__init__(args, cwd=scratch, env=minimal, stderr=subprocess.DEVNULL, **pipes)
            except Exception as exc:
                exc.child_env = presence(minimal)
                diagnostic(exc, "process", "ContainerProcess")
                raise
            with proc:
                yield proc
            if proc.returncode != 0:
                raise subprocess.CalledProcessError(proc.returncode, "worker")
        finally:
            cleanup(job.close)
        publish(results)
