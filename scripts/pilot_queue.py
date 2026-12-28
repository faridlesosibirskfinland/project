"""Persistent, bounded calibration queue. This module never changes scientific admission.

One invocation executes at most one attempt of each unfinished job. Windows 10+
uses CreateProcessW with STARTUPINFOEX/PROC_THREAD_ATTRIBUTE_JOB_LIST, so job
membership exists at process creation. The unnamed job has KILL_ON_JOB_CLOSE
and an optional aggregate commit-memory limit. Unsupported APIs fail closed.
It is a resource/lifetime boundary, not a separate-user security boundary.
Linux controls the owned direct child, uses parent-death SIGKILL and optionally
RLIMIT_AS (per-process virtual address space, not RSS). Native Windows acceptance
must be recorded on Windows; Linux controls do not establish it.

Microsoft API references:
https://learn.microsoft.com/windows/win32/procthread/job-objects
https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-createprocessw
https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-resumethread
https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-updateprocthreadattribute
https://devblogs.microsoft.com/oldnewthing/20230209-00/?p=107812
"""

from __future__ import annotations

import argparse
import codecs
import contextlib
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import uuid


ROOT = Path(__file__).resolve().parents[1]
MAX_SECONDS = 12 * 60 * 60
RETRYABLE = {"PENDING", "TIMEOUT", "RESOURCE_LIMIT", "INTERRUPTED"}
# Windows readers and virus scanners may briefly open a snapshot without
# FILE_SHARE_DELETE. Keep the existing snapshot intact while retrying the
# atomic replace. A persistent ACL/lock error must still fail closed.
WINDOWS_REPLACE_RETRY_DELAYS = (0.01, 0.02, 0.04, 0.08, 0.16, 0.25, 0.25)
# The sole released queue covered by this I/O-only compatibility repair.
WINDOWS_IO_COMPAT_FROM_SHA256 = "ec1af5a16c5b0a100565d598c97e99af7d36f2266e0e983b5e8692a3531e7e58"
WINDOWS_IO_COMPAT_TO_SHA256 = "02767ec90c4bda24385d7faffd1ef0055e497188e83fb91d63e499e67b9935cb"
WINDOWS_IO_POLICY_SHA256 = "9aae03985cbcc3338fd358180475fcb67aeab9ef39803adeff272363c8bd4303"
# One reviewed representation change. Formula, recipes and worker stay fixed.
RANKING_CORE_PATH = "MAG_REAL/scripts/ranking_core.py"
PILOT_WORKER_PATH = "scripts/pilot_workload.py"
EASE_LAYOUT_FROM_SHA256 = "03b85143d668df4de5529bd060d48dda4e917a22cfc2ed1314f7b27074f080ec"
EASE_LAYOUT_TO_SHA256 = "fb38d8fa00483d1017fd47ac5667db468c78feb07c5bf89ed0e9aae87a8f597e"
PILOT_WORKER_SHA256 = "8b2c5dd5239e6935799b11286a5cb1da604af5b0a7fe93cb8b215106662e45c4"


def layout_input_change():
    return dict(path=RANKING_CORE_PATH, from_sha256=EASE_LAYOUT_FROM_SHA256,
                to_sha256=EASE_LAYOUT_TO_SHA256)


class Blocked(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise Blocked(message)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def encode(body):
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(body):
    return hashlib.sha256(encode(body).encode("utf-8")).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path, body):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp." + uuid.uuid4().hex)
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(encode(body) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(len(WINDOWS_REPLACE_RETRY_DELAYS) + 1):
            try:
                os.replace(temporary, path)
                break
            except OSError as exc:
                if (getattr(exc, "winerror", None) not in (5, 32, 33)
                        or attempt == len(WINDOWS_REPLACE_RETRY_DELAYS)):
                    raise
                time.sleep(WINDOWS_REPLACE_RETRY_DELAYS[attempt])
    finally:
        temporary.unlink(missing_ok=True)


def finite_positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def project_path(value):
    require(type(value) is str and value and "\x00" not in value, "INVALID_PATH")
    path = Path(value)
    path = (ROOT / path).resolve() if not path.is_absolute() else path.resolve()
    require(path.is_relative_to(ROOT.resolve()), "PATH_OUTSIDE_PROJECT")
    return path


def load_plan(path):
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    require(type(plan) is dict and plan.get("schema") == 1
            and plan.get("purpose") == "CALIBRATION_ONLY", "CALIBRATION_PLAN_REQUIRED")
    jobs = plan.get("jobs")
    require(type(jobs) is list and jobs, "EMPTY_PLAN")
    identifiers = set()
    for job in jobs:
        require(type(job) is dict, "INVALID_JOB")
        name, argv = job.get("id"), job.get("argv")
        require(type(name) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,80}", name)
                and name not in identifiers, "INVALID_OR_DUPLICATE_JOB_ID")
        identifiers.add(name)
        require(type(argv) is list and argv and all(type(a) is str and "\x00" not in a for a in argv),
                "ARGV_REQUIRED")
        require(any("{result_file}" in a for a in argv) and any("{stop_file}" in a for a in argv),
                "WORKER_RESULT_AND_STOP_REQUIRED")
        require(project_path(job.get("cwd")).is_dir(), "WORKING_DIRECTORY_MISSING")
        require(finite_positive(job.get("timeout_seconds")) and job["timeout_seconds"] <= MAX_SECONDS,
                "INVALID_JOB_TIMEOUT")
        require(type(job.get("inputs")) is list and job["inputs"], "PINNED_INPUTS_REQUIRED")
        for item in job["inputs"]:
            require(type(item) is dict and type(item.get("sha256")) is str
                    and re.fullmatch(r"[0-9a-f]{64}", item["sha256"]), "INVALID_INPUT_PIN")
            project_path(item.get("path"))
    return plan


class QueueLock:
    def __init__(self, path):
        self.path, self.stream = path, None

    def __enter__(self):
        self.stream = self.path.open("a+b")
        if self.stream.tell() == 0:
            self.stream.write(b"0")
            self.stream.flush()
        self.stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.stream.close()
            self.stream = None
            raise Blocked("QUEUE_ALREADY_RUNNING") from exc
        return self

    def __exit__(self, *_):
        if self.stream is not None:
            try:
                if os.name == "nt":
                    import msvcrt
                    self.stream.seek(0)
                    msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self.stream, fcntl.LOCK_UN)
            finally:
                self.stream.close()


class Store:
    def __init__(self, path, plan):
        self.db = sqlite3.connect(path)
        self.execution_context = dict(queue_sha256=file_sha(__file__), plan_sha256=digest(plan),
                                      compatibility_receipt=None, input_changes=[])
        try:
            self.db.execute("pragma synchronous=FULL")
            with self.db:
                self.db.execute("create table if not exists receipts(name text primary key,payload text,sha256 text)")
            # Verify every persisted receipt, including previous failed attempts.
            for _, payload, sha in self.db.execute("select name,payload,sha256 from receipts"):
                require(digest(json.loads(payload)) == sha, "CHECKPOINT_CORRUPT")
            binding = dict(plan=plan, root=str(ROOT.resolve()), queue_sha256=file_sha(__file__))
            previous = self.get("plan")
            if previous is None or digest(previous) == digest(binding):
                for job in plan["jobs"]:
                    check_inputs(job)
                self.put("plan", binding)
            elif binding["queue_sha256"] == WINDOWS_IO_COMPAT_TO_SHA256:
                self.accept_windows_io_fix(previous, binding)
            else:
                self.accept_layout_fix(previous, binding)
            self.execution_context["effective_code_sha256"] = {
                item["path"]: item["sha256"] for job in plan["jobs"]
                for item in effective_input_pins(job, self.execution_context["input_changes"])
                if item["path"] in (PILOT_WORKER_PATH, RANKING_CORE_PATH)
            }
        except BaseException:
            self.db.close()
            raise

    def close(self):
        self.db.close()

    def accept_windows_io_fix(self, previous, binding):
        """Append one reviewed code transition; never rewrite the original plan.

        The manifest is emitted after the queue code is final and is pinned by
        the release SHA256SUMS. Both code versions, the unchanged plan/root,
        inputs, previous receipts and completed result bytes must still agree.
        """
        require(type(previous) is dict and set(previous) == set(binding)
                and digest(previous["plan"]) == digest(binding["plan"])
                and previous["root"] == binding["root"],
                "CHANGED_PLAN_OR_RECEIPT:plan")
        compatibility = Path(__file__).with_name("pilot_queue_compat.json")
        require(compatibility.is_file() and not compatibility.is_symlink(), "QUEUE_CODE_COMPATIBILITY_MISSING")
        data = json.loads(compatibility.read_text(encoding="utf-8"))
        require(type(data) is dict and set(data) == {"schema", "from", "to"}
                and type(data["schema"]) is int and data["schema"] == 1
                and data["from"] == WINDOWS_IO_COMPAT_FROM_SHA256
                and data["from"] == previous["queue_sha256"]
                and data["to"] == binding["queue_sha256"], "QUEUE_CODE_COMPATIBILITY_NOT_APPROVED")
        for job in binding["plan"]["jobs"]:
            check_inputs(job)
        states_from_store(self, binding["plan"])
        self.put("queue_io_compat/" + data["from"] + "/" + data["to"], dict(
            schema=1, purpose="WINDOWS_PILOT_ATOMIC_IO_FIX", from_queue_sha256=data["from"],
            to_queue_sha256=data["to"], plan_sha256=digest(binding["plan"]),
            original_plan_receipt_sha256=digest(previous), compatibility_file_sha256=file_sha(compatibility),
        ))

    def accept_layout_fix(self, previous, binding):
        """Append the exact code transition without rewriting plan or old results."""
        require(type(previous) is dict and set(previous) == set(binding)
                and digest(previous["plan"]) == digest(binding["plan"])
                and previous["root"] == binding["root"], "CHANGED_PLAN_OR_RECEIPT:plan")
        compatibility = Path(__file__).with_name("pilot_code_compat.json")
        require(compatibility.is_file() and not compatibility.is_symlink(), "CODE_COMPATIBILITY_MISSING")
        policy = json.loads(compatibility.read_text(encoding="utf-8"))
        expected_policy = dict(schema=1, purpose="EASE_CONTIGUOUS_LAYOUT_FIX",
            from_queue_sha256=WINDOWS_IO_COMPAT_TO_SHA256, to_queue_sha256=binding["queue_sha256"],
            input_change=layout_input_change())
        require(type(policy) is dict and digest(policy) == digest(expected_policy),
                "CODE_COMPATIBILITY_NOT_APPROVED")
        previous_io = None
        if previous["queue_sha256"] == WINDOWS_IO_COMPAT_FROM_SHA256:
            old_policy = Path(__file__).with_name("pilot_queue_compat.json")
            require(old_policy.is_file() and not old_policy.is_symlink()
                    and file_sha(old_policy) == WINDOWS_IO_POLICY_SHA256, "IO_COMPATIBILITY_POLICY_CHANGED")
            previous_io_name = "queue_io_compat/" + WINDOWS_IO_COMPAT_FROM_SHA256 + "/" + WINDOWS_IO_COMPAT_TO_SHA256
            old_receipt = self.get(previous_io_name)
            expected_io = dict(schema=1, purpose="WINDOWS_PILOT_ATOMIC_IO_FIX",
                from_queue_sha256=WINDOWS_IO_COMPAT_FROM_SHA256, to_queue_sha256=WINDOWS_IO_COMPAT_TO_SHA256,
                plan_sha256=digest(binding["plan"]), original_plan_receipt_sha256=digest(previous),
                compatibility_file_sha256=WINDOWS_IO_POLICY_SHA256)
            require(old_receipt is not None and digest(old_receipt) == digest(expected_io),
                    "PREVIOUS_IO_COMPATIBILITY_MISSING_OR_CHANGED")
            previous_io = dict(name=previous_io_name, sha256=digest(old_receipt))
        else:
            require(previous["queue_sha256"] == WINDOWS_IO_COMPAT_TO_SHA256,
                    "CODE_COMPATIBILITY_ORIGIN_NOT_APPROVED")
        changes = [layout_input_change()]
        for job in binding["plan"]["jobs"]:
            for path, sha in ((RANKING_CORE_PATH, EASE_LAYOUT_FROM_SHA256),
                              (PILOT_WORKER_PATH, PILOT_WORKER_SHA256)):
                pins = [item for item in job["inputs"] if item["path"] == path]
                require(len(pins) == 1 and pins[0]["sha256"] == sha, "CODE_COMPATIBILITY_INPUT_SCOPE:" + path)
            check_inputs(job, changes)
        states_from_store(self, binding["plan"])
        name = "queue_code_compat/" + WINDOWS_IO_COMPAT_TO_SHA256 + "/" + binding["queue_sha256"]
        receipt = dict(schema=1, purpose="EASE_CONTIGUOUS_LAYOUT_FIX",
            from_queue_sha256=WINDOWS_IO_COMPAT_TO_SHA256, to_queue_sha256=binding["queue_sha256"],
            input_change=layout_input_change(), plan_sha256=digest(binding["plan"]),
            original_plan_receipt_sha256=digest(previous), previous_io_receipt=previous_io,
            compatibility_file_sha256=file_sha(compatibility))
        self.put(name, receipt)
        self.execution_context.update(input_changes=changes,
            compatibility_receipt=dict(name=name, sha256=digest(receipt)),
            compatibility_file_sha256=receipt["compatibility_file_sha256"])

    def get(self, name):
        row = self.db.execute("select payload,sha256 from receipts where name=?", (name,)).fetchone()
        if row is None:
            return None
        value = json.loads(row[0])
        require(digest(value) == row[1], "CHECKPOINT_CORRUPT")
        return value

    def put(self, name, value):
        payload, sha = encode(value), digest(value)
        with self.db:
            self.db.execute("insert or ignore into receipts values(?,?,?)", (name, payload, sha))
            row = self.db.execute("select payload,sha256 from receipts where name=?", (name,)).fetchone()
            require(row == (payload, sha), "CHANGED_PLAN_OR_RECEIPT:" + name)
        return value

    def list(self, prefix):
        names = [r[0] for r in self.db.execute("select name from receipts where name like ?", (prefix + "%",))]
        return [self.get(name) for name in names]


def process_token(pid):
    if sys.platform.startswith("linux"):
        try:
            # comm can contain spaces and parentheses; starttime is field 22.
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            return None if fields[0] in ("Z", "X") else fields[19]
        except (OSError, IndexError):
            return None
    return None


class PosixChild:
    scope = "OWNED_DIRECT_CHILD; Linux parent-death signal; optional per-process RLIMIT_AS"

    def __init__(self, argv, cwd, env, output, memory_bytes):
        import resource
        parent = os.getpid()
        libc = ctypes.CDLL(None, use_errno=True) if sys.platform.startswith("linux") else None
        if libc is not None:
            libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
            libc.prctl.restype = ctypes.c_int

        def limits():
            if libc is not None:
                if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent:
                    os._exit(125)
            if memory_bytes is not None:
                resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))

        self.process = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                        stdout=output, stderr=subprocess.STDOUT,
                                        start_new_session=True, preexec_fn=limits)
        self.pid = self.process.pid

    def poll(self):
        return self.process.poll()

    def memory_exceeded(self):
        return False  # RLIMIT_AS denial is reported by the worker, not guessed from RSS.

    def terminate(self):
        if self.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)

    def close(self):
        self.terminate()


class WindowsChild:
    scope = "WINDOWS_JOB_OBJECT_OWNED_TREE; optional aggregate committed-memory limit"

    def __init__(self, argv, cwd, env, output, memory_bytes):
        import msvcrt
        c = ctypes
        DWORD, HANDLE, SIZE = c.c_uint32, c.c_void_p, c.c_size_t

        class Basic(c.Structure):
            _fields_ = [("process_time", c.c_int64), ("job_time", c.c_int64), ("flags", DWORD),
                        ("min_ws", SIZE), ("max_ws", SIZE), ("active", DWORD),
                        ("affinity", SIZE), ("priority", DWORD), ("scheduling", DWORD)]

        class IO(c.Structure):
            _fields_ = [(name, c.c_uint64) for name in ("read_ops", "write_ops", "other_ops",
                                                       "read_bytes", "write_bytes", "other_bytes")]

        class Extended(c.Structure):
            _fields_ = [("basic", Basic), ("io", IO), ("process_memory", SIZE),
                        ("job_memory", SIZE), ("peak_process", SIZE), ("peak_job", SIZE)]

        class Port(c.Structure):
            _fields_ = [("key", HANDLE), ("port", HANDLE)]

        class Startup(c.Structure):
            _fields_ = [("cb", DWORD), ("reserved", c.c_wchar_p), ("desktop", c.c_wchar_p),
                        ("title", c.c_wchar_p)] + [(n, DWORD) for n in
                        ("x", "y", "x_size", "y_size", "x_chars", "y_chars", "fill", "flags")] + [
                        ("show", c.c_uint16), ("reserved_size", c.c_uint16),
                        ("reserved_ptr", c.c_void_p), ("stdin", HANDLE), ("stdout", HANDLE), ("stderr", HANDLE)]

        class Process(c.Structure):
            _fields_ = [("process", HANDLE), ("thread", HANDLE), ("pid", DWORD), ("tid", DWORD)]

        class StartupEx(c.Structure):
            _fields_ = [("startup", Startup), ("attributes", HANDLE)]

        k = c.WinDLL("kernel32", use_last_error=True)
        signatures = {
            "CreateJobObjectW": ([HANDLE, c.c_wchar_p], HANDLE),
            "SetInformationJobObject": ([HANDLE, c.c_int, HANDLE, DWORD], c.c_int),
            "IsProcessInJob": ([HANDLE, HANDLE, c.POINTER(c.c_int)], c.c_int),
            "InitializeProcThreadAttributeList": ([HANDLE, DWORD, DWORD, c.POINTER(SIZE)], c.c_int),
            "UpdateProcThreadAttribute": ([HANDLE, DWORD, SIZE, HANDLE, SIZE, HANDLE, c.POINTER(SIZE)], c.c_int),
            "DeleteProcThreadAttributeList": ([HANDLE], None),
            "CreateIoCompletionPort": ([HANDLE, HANDLE, SIZE, DWORD], HANDLE),
            "GetQueuedCompletionStatus": ([HANDLE, c.POINTER(DWORD), c.POINTER(SIZE), c.POINTER(HANDLE), DWORD], c.c_int),
            "GetCurrentProcess": ([], HANDLE),
            "DuplicateHandle": ([HANDLE, HANDLE, HANDLE, c.POINTER(HANDLE), DWORD, c.c_int, DWORD], c.c_int),
            "CreateProcessW": ([c.c_wchar_p, c.c_wchar_p, HANDLE, HANDLE, c.c_int, DWORD,
                                HANDLE, c.c_wchar_p, c.POINTER(Startup), c.POINTER(Process)], c.c_int),
            "ResumeThread": ([HANDLE], DWORD),
            "GetExitCodeProcess": ([HANDLE, c.POINTER(DWORD)], c.c_int),
            "WaitForSingleObject": ([HANDLE, DWORD], DWORD),
            "TerminateJobObject": ([HANDLE, c.c_uint32], c.c_int),
            "TerminateProcess": ([HANDLE, c.c_uint32], c.c_int),
            "CloseHandle": ([HANDLE], c.c_int),
        }
        for name, (args, ret) in signatures.items():
            getattr(k, name).argtypes, getattr(k, name).restype = args, ret
        self.k, self.job, self.port, self.handle, self.thread = k, None, None, None, None
        self.assigned = False
        duplicates = []
        attribute_storage = None
        attributes_initialized = False
        info = Process()

        def checked(value, name):
            if not value:
                raise Blocked(name + ":" + str(c.get_last_error()))
            return value

        try:
            self.job = checked(k.CreateJobObjectW(None, None), "CREATE_JOB_OBJECT")
            limits = Extended()
            limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if memory_bytes is not None:
                limits.basic.flags |= 0x200  # JOB_OBJECT_LIMIT_JOB_MEMORY
                limits.job_memory = memory_bytes
            checked(k.SetInformationJobObject(self.job, 9, c.byref(limits), c.sizeof(limits)), "SET_JOB_LIMITS")
            self.port = checked(k.CreateIoCompletionPort(HANDLE(-1), None, 0, 1), "CREATE_COMPLETION_PORT")
            association = Port(HANDLE(1), self.port)
            checked(k.SetInformationJobObject(self.job, 7, c.byref(association), c.sizeof(association)), "ASSOCIATE_JOB_PORT")
            current = k.GetCurrentProcess()
            with open(os.devnull, "rb") as null:
                for stream in (null, output):
                    target = HANDLE()
                    checked(k.DuplicateHandle(current, HANDLE(msvcrt.get_osfhandle(stream.fileno())),
                                              current, c.byref(target), 0, True, 2), "DUPLICATE_STD_HANDLE")
                    duplicates.append(target.value)
                # The Windows 10+ creation attribute eliminates the suspended
                # but not-yet-assigned child window. Never fall back to Assign.
                attribute_size = SIZE()
                queried = k.InitializeProcThreadAttributeList(None, 1, 0, c.byref(attribute_size))
                require(not queried and c.get_last_error() == 122 and attribute_size.value > 0,
                        "JOB_ATTRIBUTES_SIZE_FAILED")  # ERROR_INSUFFICIENT_BUFFER is expected.
                attribute_storage = c.create_string_buffer(attribute_size.value)
                checked(k.InitializeProcThreadAttributeList(attribute_storage, 1, 0, c.byref(attribute_size)),
                        "INITIALIZE_JOB_ATTRIBUTES")
                attributes_initialized = True
                job_handles = (HANDLE * 1)(self.job)  # Keep the array alive through Delete.
                checked(k.UpdateProcThreadAttribute(attribute_storage, 0, 0x0002000D,
                        job_handles, c.sizeof(job_handles), None, None), "SET_CREATION_JOB_LIST")
                startup = StartupEx()
                startup.startup.cb, startup.startup.flags = c.sizeof(startup), 0x100
                startup.startup.stdin = duplicates[0]
                startup.startup.stdout = startup.startup.stderr = duplicates[1]
                startup.attributes = c.cast(attribute_storage, HANDLE)
                command = c.create_unicode_buffer(subprocess.list2cmdline(argv))
                environment = c.create_unicode_buffer("\0".join(f"{a}={b}" for a, b in sorted(env.items())) + "\0\0")
                flags = 0x4 | 0x400 | 0x08000000 | 0x00080000  # Also EXTENDED_STARTUPINFO_PRESENT.
                checked(k.CreateProcessW(argv[0], command, None, None, True, flags,
                        environment, str(cwd), c.byref(startup.startup), c.byref(info)), "CREATE_PROCESS")
                self.handle, self.thread, self.pid = info.process, info.thread, int(info.pid)
            member = c.c_int()
            checked(k.IsProcessInJob(self.handle, self.job, c.byref(member)), "CHECK_CREATED_JOB_MEMBERSHIP")
            require(bool(member.value), "CREATED_PROCESS_NOT_IN_JOB")
            self.assigned = True
            require(k.ResumeThread(self.thread) == 1, "RESUME_PRIMARY_THREAD_FAILED")
            k.CloseHandle(self.thread)
            self.thread = None
        except BaseException:
            if attributes_initialized:
                k.DeleteProcThreadAttributeList(attribute_storage)
                attributes_initialized = False
            # Also retain handles written by CreateProcess if interruption was
            # delivered immediately after the native call returned.
            self.handle = self.handle or info.process
            self.thread = self.thread or info.thread
            self.close()
            raise
        finally:
            if attributes_initialized:
                k.DeleteProcThreadAttributeList(attribute_storage)
            for handle in duplicates:
                k.CloseHandle(handle)

    def poll(self):
        state = self.k.WaitForSingleObject(self.handle, 0)
        if state == 258:  # WAIT_TIMEOUT
            return None
        require(state == 0, "WAIT_PROCESS_FAILED")
        code = ctypes.c_uint32()
        require(self.k.GetExitCodeProcess(self.handle, ctypes.byref(code)), "GET_EXIT_CODE_FAILED")
        return code.value

    def memory_exceeded(self):
        found = False
        for _ in range(100):
            message, key, overlapped = ctypes.c_uint32(), ctypes.c_size_t(), ctypes.c_void_p()
            ok = self.k.GetQueuedCompletionStatus(self.port, ctypes.byref(message),
                                                  ctypes.byref(key), ctypes.byref(overlapped), 0)
            if not ok:
                break
            found = found or message.value in (9, 10)  # process/job memory-limit notification
        return found

    def terminate(self):
        if self.handle and self.poll() is None:
            if self.assigned:
                require(self.k.TerminateJobObject(self.job, 137), "TERMINATE_OWNED_JOB_FAILED")
            else:
                require(self.k.TerminateProcess(self.handle, 137), "TERMINATE_SUSPENDED_CHILD_FAILED")
            require(self.k.WaitForSingleObject(self.handle, 5000) == 0, "OWNED_CHILD_DID_NOT_EXIT")

    def close(self):
        try:
            self.terminate()
        finally:
            # Closing the job also terminates remaining descendants of an exited worker.
            for attribute in ("thread", "job", "handle", "port"):
                handle = getattr(self, attribute, None)
                if handle:
                    self.k.CloseHandle(handle)
                    setattr(self, attribute, None)


def effective_input_pins(job, changes=()):
    require(not changes or changes == [layout_input_change()], "INPUT_COMPATIBILITY_NOT_APPROVED")
    effective = []
    for item in job["inputs"]:
        pin = dict(item)
        if changes and item["path"] == RANKING_CORE_PATH:
            require(item["sha256"] == EASE_LAYOUT_FROM_SHA256, "INPUT_COMPATIBILITY_ORIGIN_CHANGED")
            pin["sha256"] = EASE_LAYOUT_TO_SHA256
        effective.append(pin)
    return effective


def check_inputs(job, changes=()):
    effective = effective_input_pins(job, changes)
    for item in effective:
        path = project_path(item["path"])
        require(path.is_file() and not path.is_symlink() and file_sha(path) == item["sha256"],
                "CHANGED_INPUT:" + item["path"])
    return effective


def check_result_code(result, effective_inputs):
    for path, field in ((PILOT_WORKER_PATH, "implementation_sha256"), (RANKING_CORE_PATH, "ranking_core_sha256")):
        for item in effective_inputs:
            if item["path"] == path:
                require(result.get(field) == item["sha256"], "COMPLETE_RESULT_CODE_MISMATCH:" + path)


def states_from_store(store, plan):
    states = {job["id"]: "PENDING" for job in plan["jobs"]}
    jobs = {job["id"]: job for job in plan["jobs"]}
    for attempt in sorted(store.list("attempt_start:"), key=lambda x: x["sequence"]):
        require(attempt["job_id"] in states, "CHECKPOINT_UNKNOWN_JOB")
        job = jobs[attempt["job_id"]]
        effective = job["inputs"]
        if "execution" in attempt:
            execution = attempt["execution"]
            require(type(execution) is dict and execution.get("plan_sha256") == digest(plan)
                    and attempt.get("job_sha256") == digest(job), "ATTEMPT_PLAN_BINDING_CHANGED")
            changes = execution.get("input_changes")
            require(type(changes) is list, "ATTEMPT_INPUT_BINDING_CHANGED")
            effective = effective_input_pins(job, changes)
            require(digest(execution.get("effective_inputs")) == digest(effective), "ATTEMPT_INPUT_BINDING_CHANGED")
            expected_code = {item["path"]: item["sha256"] for candidate in plan["jobs"]
                for item in effective_input_pins(candidate, changes)
                if item["path"] in (PILOT_WORKER_PATH, RANKING_CORE_PATH)}
            require(execution.get("effective_code_sha256") == expected_code, "ATTEMPT_CODE_PINS_CHANGED")
            original = store.get("plan")
            reference = execution.get("compatibility_receipt")
            if reference is None:
                require(not changes and execution.get("queue_sha256") == original["queue_sha256"],
                        "ATTEMPT_CODE_BINDING_CHANGED")
            else:
                require(type(reference) is dict and set(reference) == {"name", "sha256"}
                        and type(reference["name"]) is str, "ATTEMPT_CODE_BINDING_CHANGED")
                receipt = store.get(reference["name"])
                require(changes == [layout_input_change()] and receipt is not None
                        and reference["sha256"] == digest(receipt)
                        and reference["name"] == "queue_code_compat/" + WINDOWS_IO_COMPAT_TO_SHA256 + "/"
                            + str(execution.get("queue_sha256"))
                        and receipt.get("purpose") == "EASE_CONTIGUOUS_LAYOUT_FIX"
                        and receipt.get("from_queue_sha256") == WINDOWS_IO_COMPAT_TO_SHA256
                        and receipt.get("to_queue_sha256") == execution.get("queue_sha256")
                        and receipt.get("plan_sha256") == digest(plan)
                        and receipt.get("original_plan_receipt_sha256") == digest(original)
                        and receipt.get("input_change") == layout_input_change()
                        and receipt.get("compatibility_file_sha256") == execution.get("compatibility_file_sha256"),
                        "ATTEMPT_CODE_BINDING_CHANGED")
        finish = store.get("attempt_finish:" + attempt["attempt_id"])
        if finish is None:
            continue
        require(states[attempt["job_id"]] != "COMPLETE", "ATTEMPT_AFTER_COMPLETION")
        if "execution" in attempt:
            require("execution" in finish and digest(finish["execution"]) == digest(attempt["execution"]),
                    "ATTEMPT_EXECUTION_BINDING_CHANGED")
        states[attempt["job_id"]] = finish["status"]
        if finish["status"] == "COMPLETE":
            result = Path(finish["result_file"])
            require(result.is_file() and file_sha(result) == finish["result_sha256"], "COMPLETED_RESULT_CORRUPT")
            check_result_code(json.loads(result.read_text(encoding="utf-8")), effective)
    return states


def recover_unfinished(store):
    for attempt in store.list("attempt_start:"):
        identifier = attempt["attempt_id"]
        if store.get("attempt_finish:" + identifier) is not None:
            continue
        process = store.get("attempt_process:" + identifier)
        if process and process.get("linux_starttime"):
            require(process_token(process["pid"]) != process["linux_starttime"], "PREVIOUS_OWNED_WORKER_STILL_RUNNING")
        finish = dict(
            attempt_id=identifier, job_id=attempt["job_id"], part_id=attempt["part_id"],
            status="INTERRUPTED", reason="RECOVERED_UNFINISHED_ATTEMPT", exit=None,
            elapsed_seconds=None, elapsed_status="UNKNOWN_AFTER_PROCESS_LOSS", finished_utc=now(),
            result_file=None, result_sha256=None, log_file=attempt["log_file"],
        )
        if "execution" in attempt:
            finish["execution"] = attempt["execution"]
        store.put("attempt_finish:" + identifier, finish)


class StdinWatch:
    """Poll a parent-owned stdin pipe without a reader thread or a blocked read."""

    def __init__(self, enabled):
        self.enabled, self.closed = enabled, False
        if enabled:
            self.fd = sys.stdin.fileno()
            if os.name == "nt":
                import msvcrt
                self.handle = msvcrt.get_osfhandle(self.fd)
                self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
                self.kernel.PeekNamedPipe.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
                    ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
                self.kernel.PeekNamedPipe.restype = ctypes.c_int

    def poll(self):
        if not self.enabled or self.closed:
            return self.closed
        if os.name == "nt":
            available = ctypes.c_uint32()
            if not self.kernel.PeekNamedPipe(self.handle, None, 0, None, ctypes.byref(available), None):
                error = ctypes.get_last_error()
                require(error in (109, 232, 233), "WATCH_STDIN_REQUIRES_OPEN_PIPE:" + str(error))
                self.closed = True
            elif available.value:
                self.closed = os.read(self.fd, min(available.value, 4096)) == b""
        else:
            import select
            if select.select([self.fd], [], [], 0)[0]:
                self.closed = os.read(self.fd, 4096) == b""
        return self.closed


def run_attempt(store, job, part_id, directory, part_deadline, grace, requested_stop, memory_bytes, progress,
                *, execution_context=None):
    context = execution_context or dict(queue_sha256=file_sha(__file__), compatibility_receipt=None, input_changes=[])
    require(file_sha(__file__) == context["queue_sha256"], "QUEUE_CODE_CHANGED_DURING_PART")
    if context["compatibility_receipt"] is not None:
        policy = Path(__file__).with_name("pilot_code_compat.json")
        require(policy.is_file() and not policy.is_symlink()
                and file_sha(policy) == context["compatibility_file_sha256"], "CODE_COMPATIBILITY_CHANGED_DURING_PART")
    effective = check_inputs(job, context["input_changes"])
    execution = dict(context, effective_inputs=effective)
    identifier = uuid.uuid4().hex
    folder = directory / "attempts" / identifier
    folder.mkdir(parents=True)
    output_path, result_path, stop_path = folder / "worker.log", folder / "result.json", folder / "stop.json"
    argv = [a.replace("{result_file}", str(result_path)).replace("{stop_file}", str(stop_path)) for a in job["argv"]]
    executable = shutil.which(argv[0])
    if executable is None and Path(argv[0]).is_file():
        executable = str(Path(argv[0]).resolve())
    require(executable is not None, "EXECUTABLE_MISSING")
    argv[0] = str(Path(executable).resolve())
    started = time.monotonic()
    deadline = min(part_deadline, started + job["timeout_seconds"])
    budget_reason = "PART_BUDGET" if part_deadline <= started + job["timeout_seconds"] else "JOB_BUDGET"
    start = dict(attempt_id=identifier, job_id=job["id"], job_sha256=digest(job), part_id=part_id,
                 sequence=len(store.list("attempt_start:")), started_utc=now(),
                 log_file=str(output_path), timeout_seconds=job["timeout_seconds"], execution=execution)
    store.put("attempt_start:" + identifier, start)
    print("ATTEMPT_START:", job["id"], identifier, flush=True)
    reason, status, code, child, forced = None, None, None, None, False
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
               MAG_PILOT_ATTEMPT=identifier, MAG_PILOT_JOB_ID=job["id"])
    try:
        with output_path.open("xb", buffering=0) as output, output_path.open("rb", buffering=0) as reader:
            child = (WindowsChild if os.name == "nt" else PosixChild)(
                argv, project_path(job["cwd"]), env, output, memory_bytes)
            store.put("attempt_process:" + identifier, dict(pid=child.pid, scope=child.scope,
                      linux_starttime=process_token(child.pid), started_utc=now()))
            print("OWNED_CHILD:", child.pid, child.scope, flush=True)
            while True:
                data = reader.read(65536)
                if data:
                    print(decoder.decode(data), end="", flush=True)
                current = time.monotonic()
                if child.memory_exceeded() and reason is None:
                    reason = "JOB_MEMORY_LIMIT"
                request = requested_stop()
                if request and reason is None:
                    reason = request
                    deadline = min(deadline, current + grace)
                if current >= deadline - grace and reason is None:
                    reason = budget_reason
                if reason is not None and not stop_path.exists():
                    atomic_json(stop_path, dict(reason=reason, requested_utc=now()))
                    print("COOPERATIVE_STOP:", job["id"], reason, flush=True)
                code = child.poll()
                if code is not None:
                    break
                if current >= deadline or reason == "JOB_MEMORY_LIMIT":
                    forced = True
                    child.terminate()
                    code = child.poll()
                    break
                progress(job["id"], "STOPPING" if reason else "RUNNING")
                time.sleep(min(0.1, max(0.001, deadline - current)))
            child.close()
            # Bound tail draining even if a direct-child-only platform has a writer
            # outside that supported ownership scope. The raw file remains the log.
            pending = max(0, output_path.stat().st_size - reader.tell())
            while pending:
                data = reader.read(min(65536, pending))
                if not data:
                    break
                pending -= len(data)
                print(decoder.decode(data), end="", flush=True)
            print(decoder.decode(b"", final=True), end="", flush=True)
        if code == 0:
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
                require(type(result) is dict and result.get("status") == "COMPLETE", "WORKER_NOT_COMPLETE")
                check_result_code(result, effective)
            except (OSError, ValueError, Blocked) as exc:
                print("INVALID_COMPLETE_RESULT:", type(exc).__name__, str(exc), flush=True)
                status, reason = "FAILED", "MISSING_OR_INVALID_COMPLETE_RESULT"
            else:
                status = "COMPLETE"
        elif reason == "JOB_MEMORY_LIMIT":
            status = "RESOURCE_LIMIT"
        elif reason in ("OPERATOR_STOP", "PARENT_STDIN_EOF") or code == 130:
            status = "INTERRUPTED" if reason not in ("PART_BUDGET", "JOB_BUDGET") else "TIMEOUT"
        elif reason in ("PART_BUDGET", "JOB_BUDGET") or code == 124:
            status = "TIMEOUT"
        elif code == 137:
            status = "RESOURCE_LIMIT"
        else:
            status, reason = "FAILED", reason or "WORKER_EXIT"
    except KeyboardInterrupt:
        status, reason = "INTERRUPTED", "OPERATOR_INTERRUPT"
        if not stop_path.exists():
            atomic_json(stop_path, dict(reason=reason, requested_utc=now()))
        if child is not None:
            end = time.monotonic() + min(grace, 5)
            while child.poll() is None and time.monotonic() < end:
                time.sleep(0.05)
            forced = child.poll() is None
            child.terminate()
            code = child.poll()
    finally:
        if child is not None:
            child.close()
    finish = dict(attempt_id=identifier, job_id=job["id"], part_id=part_id,
                  status=status, reason=reason, exit=code, forced_termination=forced,
                  elapsed_seconds=time.monotonic() - started, finished_utc=now(),
                  result_file=str(result_path) if status == "COMPLETE" else None,
                  result_sha256=file_sha(result_path) if status == "COMPLETE" else None,
                  log_file=str(output_path), log_sha256=file_sha(output_path), execution=execution)
    store.put("attempt_finish:" + identifier, finish)
    atomic_json(folder / "receipt.json", finish)
    print("ATTEMPT_FINISH:", job["id"], status, "EXIT:", code, flush=True)
    return finish


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        # Preserve the original diagnostic in UTF-8 before touching an inherited
        # Windows console/pipe encoding. A Russian WinError must not turn into a
        # second exception that prevents the durable part summary being saved.
        self.log.write(text)
        self.log.flush()
        try:
            self.stream.write(text)
        except UnicodeEncodeError:
            encoding = getattr(self.stream, "encoding", None) or "ascii"
            self.stream.write(text.encode(encoding, errors="backslashreplace").decode(encoding))
        self.stream.flush()
        return len(text)

    def flush(self):
        self.stream.flush()
        self.log.flush()


def run_queue(plan_path, state_directory, *, budget_seconds=5400, grace_seconds=30,
              memory_limit_mib=None, stop_file=None, summary_path=None, progress_path=None,
              watch_stdin=False):
    directory = Path(state_directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    part_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:12]
    summary_path = Path(summary_path) if summary_path else directory / "summary.json"
    progress_path = Path(progress_path) if progress_path else directory / "progress.json"
    stop_file = Path(stop_file) if stop_file else None
    part_log = directory / ("part_" + part_id + ".log")
    started = time.monotonic()
    summary = dict(schema="MAG_PILOT_QUEUE_PART_1", purpose="CALIBRATION_ONLY", part_id=part_id,
                   current_part=part_id,
                   started_utc=now(), state="BLOCKED", status="BLOCKED", done=0, total=0,
                   active=None, elapsed_seconds=0.0, remaining_seconds=0.0, jobs={}, attempts=[],
                   scientific_launch="BLOCKED", admission_changed=False, log_file=str(part_log))
    exit_code, store, locks = 2, None, contextlib.ExitStack()
    with part_log.open("x", encoding="utf-8", newline="\n") as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
            print("PURPOSE: bounded calibration queue; START_UTC:", summary["started_utc"], flush=True)
            try:
                require(finite_positive(budget_seconds) and budget_seconds <= MAX_SECONDS, "BUDGET_MUST_BE_AT_MOST_12_HOURS")
                require(type(grace_seconds) in (int, float) and math.isfinite(grace_seconds)
                        and 0 <= grace_seconds < budget_seconds, "INVALID_GRACE")
                require(memory_limit_mib is None or (type(memory_limit_mib) is int and memory_limit_mib > 0), "INVALID_MEMORY_LIMIT")
                plan = load_plan(plan_path)
                watcher = StdinWatch(watch_stdin)

                def requested_stop():
                    if stop_file is not None and stop_file.exists():
                        return "OPERATOR_STOP"
                    if watcher.poll():
                        return "PARENT_STDIN_EOF"
                    return None

                summary.update(plan_sha256=digest(plan), total=len(plan["jobs"]), budget_seconds=budget_seconds,
                               grace_seconds=grace_seconds, memory_limit_mib=memory_limit_mib)
                deadline = started + budget_seconds
                with contextlib.nullcontext(locks.enter_context(QueueLock(directory / "queue.lock"))):
                    store = Store(directory / "queue.sqlite", plan)
                    summary["execution"] = store.execution_context
                    recover_unfinished(store)
                    states = states_from_store(store, plan)
                    store.put("part_start:" + part_id, dict(part_id=part_id, started_utc=summary["started_utc"],
                              budget_seconds=budget_seconds, grace_seconds=grace_seconds, memory_limit_mib=memory_limit_mib,
                              execution=store.execution_context))

                    def progress(active, state):
                        summary.update(state=state, active=active, done=sum(s == "COMPLETE" for s in states.values()),
                                       jobs=dict(states), elapsed_seconds=time.monotonic() - started,
                                       remaining_seconds=max(0.0, deadline - time.monotonic()))
                        summary.update(part_elapsed_seconds=summary["elapsed_seconds"],
                                       part_remaining_seconds=summary["remaining_seconds"])
                        atomic_json(progress_path, summary)

                    progress(None, "RUNNING")
                    interrupted = False
                    for job in plan["jobs"]:
                        if states[job["id"]] not in RETRYABLE:
                            continue
                        if requested_stop():
                            interrupted = True
                            break
                        if time.monotonic() >= deadline - grace_seconds:
                            break
                        progress(job["id"], "RUNNING")
                        finish = run_attempt(store, job, part_id, directory, deadline, grace_seconds, requested_stop,
                                             None if memory_limit_mib is None else memory_limit_mib * 2**20, progress,
                                             execution_context=store.execution_context)
                        states[job["id"]] = finish["status"]
                        summary["attempts"].append(finish)
                        if finish["status"] == "INTERRUPTED":
                            interrupted = True
                            break
                    if interrupted:
                        final, exit_code = "INTERRUPTED", 130
                    elif all(s == "COMPLETE" for s in states.values()):
                        final, exit_code = "ALL_COMPLETE", 0
                    elif any(s == "FAILED" for s in states.values()):
                        final, exit_code = "FAILED", 1
                    else:
                        final, exit_code = "PART_COMPLETE", 0
                    summary.update(status=final, exit=exit_code, finished_utc=now())
                    progress(None, final)
            except KeyboardInterrupt:
                summary.update(state="INTERRUPTED", status="INTERRUPTED", error="OPERATOR_INTERRUPT")
                exit_code = 130
            except (Blocked, sqlite3.DatabaseError, ValueError, OSError) as exc:
                summary.update(state="BLOCKED", status="BLOCKED", error=type(exc).__name__ + ": " + str(exc))
                exit_code = 2
                print("ERROR:", summary["error"], flush=True)
            except Exception as exc:
                summary.update(state="FAILED", status="FAILED", error=type(exc).__name__ + ": " + str(exc))
                exit_code = 1
                print("ERROR:", summary["error"], flush=True)
            summary.update(exit=exit_code, finished_utc=now(), active=None,
                           elapsed_seconds=time.monotonic() - started)
            summary["part_elapsed_seconds"] = summary["elapsed_seconds"]
            summary["part_remaining_seconds"] = summary["remaining_seconds"]
            try:
                # The progress snapshot is telemetry. A permanently locked
                # snapshot must not prevent the durable summary or change the
                # process exit after that summary has recorded its exit code.
                try:
                    atomic_json(progress_path, summary)
                except OSError as exc:
                    summary["progress_snapshot_error"] = type(exc).__name__ + ": " + str(exc)
                    print("WARNING: final progress snapshot:", summary["progress_snapshot_error"], flush=True)
                if store is not None:
                    store.put("part_finish:" + part_id, summary)
                atomic_json(summary_path, summary)
                print("FINISH_UTC:", summary["finished_utc"], "STATUS:", summary["status"], "EXIT:", exit_code, flush=True)
                print("SUMMARY:", summary_path, "LOG:", part_log, flush=True)
            finally:
                if store is not None:
                    store.close()
                locks.close()
    return exit_code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--budget-seconds", type=float, default=5400)
    parser.add_argument("--grace-seconds", type=float, default=30)
    parser.add_argument("--memory-limit-mib", type=int)
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--progress", type=Path)
    parser.add_argument("--watch-stdin", action="store_true", help="Parent pipe EOF requests an operator stop")
    args = parser.parse_args(argv)
    return run_queue(args.plan, args.state, budget_seconds=args.budget_seconds,
                     grace_seconds=args.grace_seconds, memory_limit_mib=args.memory_limit_mib,
                     stop_file=args.stop_file, summary_path=args.summary, progress_path=args.progress,
                     watch_stdin=args.watch_stdin)


if __name__ == "__main__":
    raise SystemExit(main())
