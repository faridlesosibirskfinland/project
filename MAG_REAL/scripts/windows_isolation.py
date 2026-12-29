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
import tempfile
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


def check(ok):
    if not ok:
        raise c.WinError(c.get_last_error())


def verify_token():
    """Check primary token, not the impersonation state of a single thread."""
    token = P()
    check(api("advapi32", "OpenProcessToken", D, [P, D, P])(P(-1), 8, c.byref(token)))
    try:
        value, length = D(), D()
        get = api("advapi32", "GetTokenInformation", D, [P, D, P, D, P])
        check(get(token, 29, c.byref(value), 4, c.byref(length)))  # TokenIsAppContainer
        need(value.value == 1, "WORKER_NOT_APPCONTAINER")
        groups = c.create_string_buffer(4096)
        check(get(token, 30, groups, c.sizeof(groups), c.byref(length)))  # TokenCapabilities
        need(D.from_buffer(groups).value == 0, "WORKER_UNEXPECTED_CAPABILITIES")
    finally:
        api("kernel32", "CloseHandle", D, [P])(token)
    return "appcontainer-no-capabilities"


@contextmanager
def profile():
    name = "MAG.Worker." + uuid.uuid4().hex
    sid = P()
    create = api("userenv", "CreateAppContainerProfile", c.c_long, [W, W, W, P, D, P])
    delete = api("userenv", "DeleteAppContainerProfile", c.c_long, [W])
    result = create(name, name, "MAG isolated worker", None, 0, c.byref(sid))
    need(result == 0, "APPCONTAINER_CREATE_" + str(result & 0xFFFFFFFF))
    try:
        text = W()
        check(api("advapi32", "ConvertSidToStringSidW", D, [P, P])(sid, c.byref(text)))
        try:
            yield sid, text.value
        finally:
            api("kernel32", "LocalFree", P, [P])(text)
    finally:
        api("advapi32", "FreeSid", P, [P])(sid)
        need(delete(name) == 0, "APPCONTAINER_CLEANUP")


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
            self._close_pipe_fds(p2cread, p2cwrite, c2pread, c2pwrite, errread, errwrite)

    def _start(self, args, cwd, env, handles):
        init = api("kernel32", "InitializeProcThreadAttributeList", D, [P, D, D, P])
        update = api("kernel32", "UpdateProcThreadAttribute", D, [P, D, S, P, S, P, P])
        create = api("kernel32", "CreateProcessW", D, [W, W, P, P, D, D, P, W, P, P])
        length = S()
        init(None, 2, 0, c.byref(length))
        need(length.value > 0, "CONTAINER_ATTRIBUTE_SIZE")
        attrs = c.create_string_buffer(length.value)
        check(init(attrs, 2, 0, c.byref(length)))
        try:
            caps = Capabilities(self.sid, None, 0, 0)
            inherited = (P * 3)(*handles)
            for attribute, item in [(0x20009, caps), (0x20002, inherited)]:
                check(update(attrs, 0, attribute, c.byref(item), c.sizeof(item), None, None))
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
            environment = c.create_unicode_buffer("".join(k + "=" + v + "\0" for k, v in sorted(env.items())))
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
                )
            )
            try:
                self.job.assign(info.pid)
                check(api("kernel32", "ResumeThread", D, [P])(info.thread) != 0xFFFFFFFF)
                self._handle = subprocess.Handle(info.process)
                self.pid = info.pid
                self._child_created = True
            except BaseException:
                api("kernel32", "TerminateProcess", D, [P, D])(info.process, 1)
                api("kernel32", "CloseHandle", D, [P])(info.process)
                raise
            finally:
                api("kernel32", "CloseHandle", D, [P])(info.thread)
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

    with profile() as (sid, sid_text), tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        base = Path(tmp).resolve()
        scratch = base / "work"
        scratch.mkdir()
        # Grant access before copying so children inherit only these local ACLs.
        system = Path(os.environ["SystemRoot"])
        for folder, options in (
            (base, ["/grant", "*" + sid_text + ":(OI)(CI)RX"]),
            (scratch, ["/grant", "*" + sid_text + ":(OI)(CI)M"]),
            (scratch, ["/setintegritylevel", "(OI)(CI)L"]),
        ):
            subprocess.run(
                [str(system / "System32/icacls.exe"), str(folder), *options],
                stdout=subprocess.DEVNULL,
                check=True,
            )
        runtime = Path(sys.executable).parent.resolve()
        need(runtime.parent == ROOT / "MAG_REAL" and runtime.name.startswith("env313_"), "WORK_RUNTIME")
        checked_tree(runtime)
        selected=Path(script).name=="release_worker.py"
        def exclude(folder,names):
            if selected and Path(folder).name=="site-packages":
                return [n for n in names if not n.startswith(("numpy","scipy"))]
            return []
        shutil.copytree(runtime, base / "python", copy_function=shutil.copyfile,ignore=exclude)
        for relative in ("MAG_REAL/scripts", "MAG_Handoff/app", "checked/scripts"):
            target = base / relative
            target.mkdir(parents=True)
            for path in (ROOT / relative).iterdir():
                if selected and (relative!="MAG_REAL/scripts" or path.name not in
                        {"release_worker.py","worker_guard.py","windows_isolation.py","ranking_core.py","boot.py"}):
                    continue
                if path.suffix in (".py", ".json") and path.is_file() and not path.is_symlink():
                    shutil.copyfile(path, target / path.name)
        results = copy_inputs(request, base, scratch)
        args[0] = str(base / "python/python.exe")
        args[-1] = str(base / "MAG_REAL/scripts" / Path(script).name)
        minimal = {
            k: "1"
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        }
        minimal.update(SystemRoot=str(system), PATH=str(system / "System32"), CUDA_VISIBLE_DEVICES="")
        for key in ("HOME", "USERPROFILE", "TEMP", "TMP", "TMPDIR", "SQLITE_TMPDIR"):
            minimal[key] = str(scratch)
        job = _WindowsJob(worker=True)
        stack.callback(job.close)
        proc = ContainerProcess.__new__(ContainerProcess)
        proc.job, proc.sid = job, sid
        proc.__init__(args, cwd=scratch, env=minimal, stderr=subprocess.DEVNULL, **pipes)
        with proc:
            yield proc
        need(proc.returncode == 0, "APPCONTAINER_WORKER_FAILED")
        job.close()
        publish(results)
