"""Isolated native Windows acceptance of R01 catalogue/disk components.

No package installation, network request, production database or real dataset
is used. The existing prepared MAG environment runs only tiny control cases.
This is neither a speed pilot nor scientific admission. --local-control is an
explicit NON_NATIVE maintainer mode; it cannot establish Windows acceptance.
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_q10_windows import (Blocked, Tee, copy_release, file_sha, git,
                               installed_python, ordinary_file, require, safe_relative)

# Engineering guard against a hung tiny control process. This is not a
# research duration, throughput estimate, training limit, or dataset slice.
CONTROL_TIMEOUT_SECONDS = 900
CHECK_PATH = "scripts/check_r01_catalog_integration.py"
LIBRARY_CHECKS = ("scripts/check_r01_library_contract.py",
                  "scripts/check_r01_library_integration.py")
PROBE_CODE = """import json,platform,numpy,scipy,torch
print('R01_RUNTIME_JSON='+json.dumps(dict(python=platform.python_version(),
numpy=numpy.__version__,scipy=scipy.__version__,torch=torch.__version__,
platform=platform.system(),training_device='cpu')),flush=True)
"""
LIBRARY_PROBE_CODE = """import json,platform,numpy,scipy,torch,pandas
from importlib.metadata import version
print('R01_RUNTIME_JSON='+json.dumps(dict(python=platform.python_version(),
numpy=numpy.__version__,scipy=scipy.__version__,torch=torch.__version__,
pandas=pandas.__version__,recbole=version('recbole'),
platform=platform.system(),training_device='cpu',
library_profile='R01 four routes; quick_start/hyper_tuning/Ray not included')),flush=True)
"""
WINDOWS_BOOTSTRAP = """import sys,subprocess
if sys.stdin.readline() != 'MAG_R01_RUN\\n':
    raise SystemExit('R01_JOB_NOT_ASSIGNED')
sys.stdin.close()
raise SystemExit(subprocess.call(sys.argv[1:],stdin=subprocess.DEVNULL,close_fds=True))
"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def is_windows():
    return os.name == "nt"


class ChildFailure(RuntimeError):
    def __init__(self, message, exit_code=None):
        super().__init__(message)
        self.exit_code = exit_code


class _WindowsJob:
    """Own descendants even after their initial process exits.

Microsoft Job Objects / AssignProcessToJobObject / extended limit information:
https://learn.microsoft.com/windows/win32/procthread/job-objects
https://learn.microsoft.com/windows/win32/api/jobapi2/nf-jobapi2-assignprocesstojobobject
The anonymous, non-inheritable handle has KILL_ON_JOB_CLOSE and no breakaway.
Only the guarded bootstrap runs until assignment succeeds. No ML/test code
can create descendants in the interval before the job assignment.
"""
    def __init__(self, *, worker=False):
        import ctypes as c
        self.c = c
        class Basic(c.Structure):
            _fields_ = [("PerProcessUserTimeLimit", c.c_int64), ("PerJobUserTimeLimit", c.c_int64),
                ("LimitFlags", c.c_uint32), ("MinimumWorkingSetSize", c.c_size_t),
                ("MaximumWorkingSetSize", c.c_size_t), ("ActiveProcessLimit", c.c_uint32),
                ("Affinity", c.c_size_t), ("PriorityClass", c.c_uint32), ("SchedulingClass", c.c_uint32)]
        class Counters(c.Structure):
            _fields_ = [(name, c.c_uint64) for name in ("ReadOperationCount", "WriteOperationCount",
                "OtherOperationCount", "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]
        class Extended(c.Structure):
            _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", Counters),
                ("ProcessMemoryLimit", c.c_size_t), ("JobMemoryLimit", c.c_size_t),
                ("PeakProcessMemoryUsed", c.c_size_t), ("PeakJobMemoryUsed", c.c_size_t)]
        kernel = self.kernel = c.WinDLL("kernel32", use_last_error=True)
        declarations = {
            "CreateJobObjectW": ([c.c_void_p, c.c_wchar_p], c.c_void_p),
            "SetInformationJobObject": ([c.c_void_p, c.c_int, c.c_void_p, c.c_uint32], c.c_int),
            "OpenProcess": ([c.c_uint32, c.c_int, c.c_uint32], c.c_void_p),
            "AssignProcessToJobObject": ([c.c_void_p, c.c_void_p], c.c_int),
            "CloseHandle": ([c.c_void_p], c.c_int)}
        for name, (arguments, returns) in declarations.items():
            getattr(kernel, name).argtypes = arguments
            getattr(kernel, name).restype = returns
        self.handle = kernel.CreateJobObjectW(None, None)
        if not self.handle:
            self._raise_api("CreateJobObjectW")
        limits = Extended()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if worker:
            limits.BasicLimitInformation.LimitFlags |= 0x108
            limits.BasicLimitInformation.ActiveProcessLimit = 1
            limits.ProcessMemoryLimit = 8 * 2**30
        if not kernel.SetInformationJobObject(self.handle, 9, c.byref(limits), c.sizeof(limits)):
            try:
                self._raise_api("SetInformationJobObject")
            except OSError as primary:
                try:
                    self.close()
                except OSError as secondary:
                    primary.add_note("CloseHandle: " + str(secondary.winerror))
                raise

    def _raise_api(self, name):
        error = self.c.WinError(self.c.get_last_error())
        error.operation = name
        raise error

    def assign_handle(self, process_handle):
        """Assign the suspended process directly. Never reopen it by PID."""
        if not self.kernel.AssignProcessToJobObject(self.handle, process_handle):
            self._raise_api("AssignProcessToJobObject")

    def assign(self, pid):
        # PROCESS_SET_QUOTA | PROCESS_TERMINATE, required by the documented API.
        process_handle = self.kernel.OpenProcess(0x0101, False, pid)
        if not process_handle:
            raise Blocked("WINDOWS_JOB_OPEN_PROCESS_FAILED " + str(self.c.get_last_error()))
        try:
            if not self.kernel.AssignProcessToJobObject(self.handle, process_handle):
                raise Blocked("WINDOWS_JOB_ASSIGN_FAILED " + str(self.c.get_last_error()))
        finally:
            require(self.kernel.CloseHandle(process_handle), "WINDOWS_PROCESS_HANDLE_CLOSE_FAILED")

    def close(self):
        if self.handle is not None:
            if not self.kernel.CloseHandle(self.handle):
                self._raise_api("CloseHandle.job")
            self.handle = None


def _guarded_command(command, temporary):
    require(command[1:6] == ["-I", "-X", "utf8", "-B", "-u"], "INVALID_CONTROL_PYTHON_COMMAND")
    # CPython 3.13 getpath.py lets an active "import site" in ._pth
    # override site_import, so -S alone on env313 is insufficient here.
    # The verified bare runtime supervises only stdlib subprocess code.
    # Actual ML imports remain in the prepared environment, after assignment.
    runtime = ordinary_file(temporary, safe_relative("runtime/python.exe"))
    pth = ordinary_file(temporary, safe_relative("runtime/python313._pth"))
    active = [line.partition("#")[0].strip() for line in pth.read_text(encoding="utf-8").splitlines()]
    require([line for line in active if line] == ["python313.zip", "."], "CONTROL_BOOTSTRAP_SITE_DISABLED_REQUIRED")
    return [str(runtime), "-I", "-S", "-X", "utf8", "-B", "-u", "-c", WINDOWS_BOOTSTRAP, *command]


def _stop_tree(process, job=None):
    """Release our process ownership even when the initial process has exited."""
    if job is not None:
        job.close()  # The job owns descendants independently of leader PID.
        if process.poll() is None:
            # Also covers assignment failure: bootstrap is still waiting and
            # has not been permitted to execute any ML or control code.
            process.kill()
    else:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
        # A reaped leader does not imply its descendants stopped on SIGTERM.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=5)


def run_command(command, temporary, *, environment, timeout, on_line=None):
    """Stream combined output; finite deadline and cleanup on every exception."""
    native = is_windows()
    options = dict(cwd=temporary, env=environment, stdin=subprocess.PIPE if native else subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8", errors="replace", bufsize=1)
    if native:
        options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        options["start_new_session"] = True
    job = _WindowsJob() if native else None
    process = None
    reader = None
    try:
        process = subprocess.Popen(_guarded_command(command, temporary) if native else command, **options)
        if job is not None:
            job.assign(process.pid)
            process.stdin.write("MAG_R01_RUN\n")
            process.stdin.flush()
            process.stdin.close()
        messages = queue.Queue()
        def read():
            try:
                for line in process.stdout:
                    messages.put(line)
            except Exception as error:
                messages.put(error)
            finally:
                messages.put(None)
        reader = threading.Thread(target=read, name="r01-control-output", daemon=True)
        reader.start()
        ended = False
        deadline = time.monotonic() + timeout
        heartbeat = time.monotonic() + 30
        while not ended or process.poll() is None:
            current = time.monotonic()
            if current >= deadline:
                raise ChildFailure("CONTROL_TIMEOUT: tiny controls did not finish within "
                                   + str(timeout) + " seconds; no research-time inference")
            if current >= heartbeat:
                print("ISOLATED_CONTROL_STILL_RUNNING")
                heartbeat = current + 30
            try:
                item = messages.get(timeout=min(0.2, deadline - current))
            except queue.Empty:
                continue
            if item is None:
                ended = True
            elif isinstance(item, Exception):
                raise RuntimeError("CONTROL_OUTPUT_READ_FAILED") from item
            else:
                line = item.rstrip("\r\n")
                print("CONTROL", line.replace(str(temporary), "<isolated-copy>"))
                if on_line is not None:
                    on_line(line)
        code = process.wait(timeout=1)
        if code:
            raise ChildFailure("CONTROL_EXIT " + str(code), code)
        return code
    finally:
        if process is not None:
            _stop_tree(process, job)
            if process.stdin is not None and not process.stdin.closed:
                process.stdin.close()
        elif job is not None:
            job.close()
        if reader is not None and reader.ident is not None:
            reader.join(timeout=5)
            if reader.is_alive():
                raise RuntimeError("CONTROL_OUTPUT_THREAD_DID_NOT_STOP")
        if process is not None:
            process.stdout.close()


def _arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-control", action="store_true")
    parser.add_argument("--library", action="store_true",
                        help="Only the four newly integrated library routes; no earlier native groups")
    parser.add_argument("--dependency-path", action="append", default=[])
    return parser.parse_args(argv)


def _artifacts(directory, stem, log_path, receipt):
    """Publish only this run's concise receipt and log, never dataset/state."""
    json_path, archive_path = directory / (stem + ".json"), directory / (stem + ".zip")
    payload = (json.dumps(receipt, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    json_created = False
    archive_created = False
    try:
        with json_path.open("xb") as stream:
            json_created = True
            stream.write(payload)
        with archive_path.open("xb") as stream:
            archive_created = True
            with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("result.json", payload)
                archive.write(log_path, "check.log")
    except BaseException:
        if archive_created:
            archive_path.unlink(missing_ok=True)
        if json_created:
            json_path.unlink(missing_ok=True)
        raise
    return json_path, archive_path


def main(root=ROOT, argv=None):
    root = Path(root).resolve()
    directory = root / "logs"
    directory.mkdir(exist_ok=True)
    stem = "r01_windows_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    log_path = directory / (stem + ".log")
    receipt = dict(schema=1, purpose="R01 isolated component acceptance", start_utc=now(),
        platform=platform.system(), controller_python=platform.python_version(),
        mode="NATIVE_WINDOWS", scientific_run="NOT_PERFORMED",
        speed_measurement="NOT_PERFORMED", method_qualification="UNCHANGED",
        production_state="LIVE_STATE_DATABASES_NOT_OPENED",
        study_datasets="NOT_OPENED_FOR_TRAINING_OR_EVALUATION",
        shipped_assets="MANIFEST_BYTES_VERIFIED_AND_COPIED",
        native_owner_acceptance="NOT_RECORDED", control_timeout_seconds=CONTROL_TIMEOUT_SECONDS,
        timeout_reason="finite guard for tiny controls, not research or fit budget",
        timeout_scope="per child: runtime version probe and catalogue integration",
        limitations=["tiny synthetic controls only", "no complete 122-method scientific run",
            "no performance or full-data RAM claim", "no optimizer checkpoint acceptance",
            "no OS-level final-label isolation acceptance", "no browser visual acceptance"])
    original, head = None, None
    code = 1
    with log_path.open("x", encoding="utf-8", buffering=1) as log:
        tee = Tee(sys.stdout, log, root)
        with contextlib.redirect_stdout(tee), contextlib.redirect_stderr(tee):
            print("TASK=R01_COMPONENT_ACCEPTANCE START=" + receipt["start_utc"], "LOG=logs/" + log_path.name)
            print("PURPOSE: copied tiny production-adapter/catalogue/disk controls; no pilot or scientific run")
            try:
                args = _arguments(argv)
                entry_name = "CHECK_R01_LIBRARY.cmd" if args.library else "CHECK_R01.cmd"
                checks = ([(name, ["-v"]) for name in LIBRARY_CHECKS] if args.library
                          else [(CHECK_PATH, ["--include-neural", "-v"])])
                receipt["component_profile"] = "R01_LIBRARY_FOUR" if args.library else "R01_NATIVE_THIRTEEN"
                if args.library:
                    receipt["component_methods"] = ["NeuMF", "RecVAE", "DiffRec", "NGCF"]
                    receipt["purpose"] = "R01 isolated four-library-route acceptance"
                    receipt["library_dependency_scope"] = "R01 routes only; full RecBole Requires-Dist is not claimed"
                    receipt["limitations"].remove("no optimizer checkpoint acceptance")
                    receipt["limitations"].append("no mid-epoch or full-study optimizer checkpoint acceptance")
                print("COMPONENT_PROFILE", receipt["component_profile"])
                receipt["mode"] = "NON_NATIVE_LOCAL_CONTROL" if args.local_control else "NATIVE_WINDOWS"
                print("MODE", receipt["mode"])
                if not args.local_control and not is_windows():
                    raise Blocked("Run " + entry_name + " on the student's Windows machine; native acceptance is not available on this OS.")
                if args.dependency_path and not args.local_control:
                    raise Blocked("Dependency overrides are allowed only with --local-control (NON_NATIVE).")
                dependencies = [str(Path(value).resolve(strict=True)) for value in args.dependency_path]
                require(all(Path(value).is_dir() for value in dependencies), "Invalid local dependency directory")
                if git(root, "status", "--porcelain", "--untracked-files=no"):
                    raise Blocked("Tracked files are modified. Preserve changes before updating the working copy.")
                head = git(root, "rev-parse", "HEAD")
                receipt["commit"] = head
                print("COMMIT", head)
                with tempfile.TemporaryDirectory(prefix="mag-r01-control-") as temporary_name:
                    temporary = Path(temporary_name)
                    original = copy_release(root, temporary)
                    require(all(name in original for name, _ in checks),
                            "Selected R01 checker is absent from the verified release manifest")
                    receipt["manifest_sha256"] = original["SHA256SUMS"]
                    receipt["checked_source_files"] = len(original) - 1
                    if args.local_control:
                        executable = Path(sys.executable).resolve()
                        receipt["runtime_signature"] = "NON_NATIVE_LOCAL_INTERPRETER"
                    else:
                        try:
                            executable, signature = installed_python(root, temporary)
                        except Blocked as error:
                            raise Blocked(str(error).replace("CHECK_Q10.cmd", entry_name)) from error
                        receipt["runtime_signature"] = signature
                        receipt["installed_environment"] = executable.parent.name
                    print("RUNTIME_SIGNATURE", receipt["runtime_signature"])
                    work = temporary / "control-tmp"
                    work.mkdir()
                    (temporary / "logs").mkdir(exist_ok=True)
                    environment = dict(os.environ, TMP=str(work), TEMP=str(work), TMPDIR=str(work),
                        TORCH_HOME=str(work / "torch"), XDG_CACHE_HOME=str(work / "cache"),
                        TORCHINDUCTOR_CACHE_DIR=str(work / "inductor"))
                    prefix = [str(executable), "-I", "-X", "utf8", "-B", "-u"]
                    def runtime_line(line):
                        if line.startswith("R01_RUNTIME_JSON="):
                            require("runtime" not in receipt, "Duplicate runtime probe receipt")
                            receipt["runtime"] = json.loads(line.split("=", 1)[1])
                    probe = "import sys;sys.path[:0]=" + repr(dependencies) + ";\n" + (
                        LIBRARY_PROBE_CODE if args.library else PROBE_CODE)
                    print("COMMAND_ROLE RUNTIME_VERSION_PROBE; installed environment only in native mode")
                    run_command(prefix + ["-c", probe], temporary, environment=environment,
                                timeout=CONTROL_TIMEOUT_SECONDS, on_line=runtime_line)
                    require("runtime" in receipt, "Runtime probe produced no version receipt")
                    if args.library:
                        require(receipt["runtime"].get("recbole") == "1.2.1", "Wrong RecBole version")
                    receipt["completed_controls"] = []
                    for check_path, flags in checks:
                        command = prefix + [str(temporary / check_path), *flags]
                        for dependency in dependencies:
                            command.extend(["--dependency-path", dependency])
                        print("COMMAND_ROLE", check_path, " ".join(flags))
                        run_command(command, temporary, environment=environment, timeout=CONTROL_TIMEOUT_SECONDS)
                        receipt["completed_controls"].append(dict(path=check_path, exit=0))
                    receipt["child_exit"] = 0
                receipt["isolated_copy_cleanup"] = "COMPLETE"
                code = 0
            except Blocked as error:
                code = 2
                receipt["error"] = str(error)
                print("BLOCKED", error)
            except KeyboardInterrupt:
                code = 130
                receipt["error"] = "Interrupted by operator; isolated child cleanup attempted"
                print("INTERRUPTED")
            except SystemExit as error:
                code = 2
                receipt["error"] = "Checker argument parsing ended with exit " + str(error.code)
                print("BLOCKED", receipt["error"])
            except Exception as error:
                receipt["error"] = type(error).__name__ + ": " + str(error)
                if isinstance(error, ChildFailure):
                    receipt["child_exit"] = error.exit_code
                print("ERROR", receipt["error"])
            finally:
                if original is not None:
                    try:
                        for name, digest in original.items():
                            require(file_sha(ordinary_file(root, safe_relative(name))) == digest,
                                    "Source checkout changed: " + name)
                        require(git(root, "rev-parse", "HEAD") == head, "Git HEAD changed")
                        require(not git(root, "status", "--porcelain", "--untracked-files=no"),
                                "Tracked working copy changed")
                        receipt["source_unchanged"] = True
                        print("PASS verified source bytes and Git HEAD unchanged")
                    except Exception as error:
                        code = 1
                        receipt["source_unchanged"] = False
                        receipt["source_error"] = type(error).__name__ + ": " + str(error)
                        print("ERROR", receipt["source_error"])
                success = "PASS_NON_NATIVE" if receipt["mode"] == "NON_NATIVE_LOCAL_CONTROL" else "PASS_NATIVE_COMPONENTS"
                receipt.update(end_utc=now(), exit=code,
                    status={0: success, 2: "BLOCKED", 130: "INTERRUPTED"}.get(code, "FAIL"))
                print("END=" + receipt["end_utc"], "STATUS=" + receipt["status"], "EXIT=" + str(code))
            try:
                json_path, archive_path = _artifacts(directory, stem, log_path, receipt)
            except Exception as error:
                code = 1
                receipt.update(exit=1, status="FAIL", end_utc=now(),
                    artifact_error=type(error).__name__ + ": " + str(error))
                print("ERROR saving concise receipt/archive", receipt["artifact_error"])
                # The colliding destination may belong to another run. Use
                # another exclusive name; _artifacts removes only files it
                # created itself. Never replace an existing receipt.
                with contextlib.suppress(OSError):
                    error_path = directory / (stem + "_error_" + uuid.uuid4().hex + ".json")
                    with error_path.open("x", encoding="utf-8") as stream:
                        json.dump(receipt, stream, ensure_ascii=False, indent=2)
                        stream.write("\n")
                print("END=" + receipt["end_utc"], "STATUS=FAIL EXIT=1")
            else:
                print("SEND_ARCHIVE=logs/" + archive_path.name)
                print("RECEIPT=logs/" + json_path.name)
            print("SEND_LOG=logs/" + log_path.name)
            print("No scientific admission, full-data runtime estimate or researcher acceptance is granted.")
    return code


if __name__ == "__main__":
    sys.exit(main())
