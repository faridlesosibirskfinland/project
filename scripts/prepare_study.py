"""Collect the target machine profile and exercise only the new study components.

This command does not download inputs, install packages, run a scientific series,
change admission, or touch existing run state. The saved report is engineering
evidence. Scientific acceptance requires the full registered protocol.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import ctypes
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
import zipfile


ROOT = Path(__file__).resolve().parents[1]
CHECKS = (
    "scripts/check_r01_block.py",
    "scripts/check_ctr_full_block.py",
    "scripts/check_conet_core.py",
)
COMPONENTS = (
    "MAG_REAL/scripts/r01_block.py", "MAG_REAL/scripts/ctr_full_block.py",
    "MAG_REAL/scripts/conet_core.py", "MAG_REAL/scripts/executor_core.py",
    "MAG_REAL/scripts/validation_core.py", "MAG_REAL/scripts/outcome_core.py",
    "MAG_REAL/scripts/ranking_core.py", "MAG_REAL/scripts/study_metrics.py",
    "MAG_REAL/scripts/full_core.py", "MAG_REAL/scripts/library_engine.py",
    "MAG_REAL/scripts/library_catalog.py",
)


class Blocked(RuntimeError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log
        self.lock = threading.RLock()

    def write(self, text):
        with self.lock:
            self.stream.write(text)
            self.stream.flush()
            self.log.write(text)
            self.log.flush()
        return len(text)

    def flush(self):
        with self.lock:
            self.stream.flush()
            self.log.flush()


def query(args, timeout=20):
    """Read small public system facts; never invoke a shell."""
    result = subprocess.run(
        args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, encoding="utf-8", errors="replace",
        timeout=timeout, check=False,
    )
    if result.returncode:
        raise RuntimeError(f"{Path(args[0]).name}: exit {result.returncode}")
    return result.stdout.strip()


def windows_memory():
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
            (name, ctypes.c_uint64) for name in (
                "total_physical", "available_physical", "total_pagefile",
                "available_pagefile", "total_virtual", "available_virtual",
                "available_extended_virtual",
            )
        ]
    value = MemoryStatus()
    value.length = ctypes.sizeof(value)
    call = ctypes.windll.kernel32.GlobalMemoryStatusEx
    call.argtypes, call.restype = [ctypes.POINTER(MemoryStatus)], ctypes.c_int
    if not call(ctypes.byref(value)):
        raise OSError("GlobalMemoryStatusEx failed")
    return {"total_bytes": value.total_physical,
            "available_bytes_at_capture": value.available_physical}


def memory_profile():
    if os.name == "nt":
        return windows_memory()
    if sys.platform.startswith("linux"):
        rows = {}
        with open("/proc/meminfo", encoding="ascii") as stream:
            for line in stream:
                key, value = line.split(":", 1)
                rows[key] = int(value.strip().split()[0]) * 1024
        return {"total_bytes": rows["MemTotal"],
                "available_bytes_at_capture": rows.get("MemAvailable")}
    return {"total_bytes": None, "available_bytes_at_capture": None,
            "status": "UNSUPPORTED_PLATFORM"}


def machine_profile():
    warnings = []
    try:
        memory = memory_profile()
    except (OSError, ValueError, KeyError) as error:
        memory = {"status": "UNKNOWN"}
        warnings.append("Memory query: " + type(error).__name__)
    cpu = platform.processor() or platform.machine()
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                    r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            warnings.append("CPU model registry query failed")
    disk = shutil.disk_usage(ROOT)
    gpu = {"status": "NVIDIA_SMI_NOT_FOUND", "devices": []}
    executable = shutil.which("nvidia-smi")
    if executable:
        try:
            rows = query([executable, "--query-gpu=name,memory.total,driver_version",
                          "--format=csv,noheader,nounits"])
            devices = []
            for row in csv.reader(io.StringIO(rows)):
                if len(row) != 3:
                    raise ValueError("GPU fields")
                devices.append({"name": row[0].strip(), "memory_mib": int(row[1]),
                                "driver_version": row[2].strip()})
            gpu = {"status": "OBSERVED", "devices": devices}
        except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as error:
            gpu["status"] = "QUERY_FAILED"
            warnings.append("GPU query: " + type(error).__name__)
    return {
        "platform": platform.system(), "release": platform.release(),
        "windows_edition": platform.win32_edition() if os.name == "nt" else None,
        "architecture": platform.machine(), "cpu_model": cpu,
        "logical_cpus": os.cpu_count(), "memory": memory,
        "project_volume": {"total_bytes": disk.total,
                           "free_bytes_at_capture": disk.free},
        "nvidia_gpu": gpu,
        "other_gpu": "NOT_QUERIED",
        "scope": "OS observation; scheduler/job/container limits and sustained speed unmeasured",
        "warnings": warnings,
    }


def manifest_file(relative, expected):
    path = ROOT / relative
    if not path.is_file() or path.is_symlink():
        raise Blocked("Missing regular release file: " + relative)
    data = path.read_bytes()
    possibilities = (data, data.replace(b"\r\n", b"\n"),
                     data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    for candidate in possibilities:
        if hashlib.sha256(candidate).hexdigest() == expected:
            return candidate
    raise Blocked("Changed release file: " + relative)


def installed_python():
    manifest = {}
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not re.fullmatch(r"[0-9a-f]{64}  .+", line) or line[66:] in manifest:
            raise Blocked("Malformed release manifest")
        manifest[line[66:]] = line[:64]
    original_name = "MAG_REAL/scripts/original.json"
    wheels_name = "MAG_REAL/scripts/wheels.json"
    if not {original_name, wheels_name} <= set(manifest):
        raise Blocked("Runtime manifests are absent from this release")
    original = json.loads(manifest_file(original_name, manifest[original_name]))
    manifest_file(wheels_name, manifest[wheels_name])
    signature = hashlib.sha256((manifest[wheels_name] + json.dumps(
        {key: value for key, value in original.items() if key.startswith("runtime/")},
        sort_keys=True,
    )).encode()).hexdigest()
    directory = ROOT / "MAG_REAL" / ("env313_" + signature[:16])
    executable, ready = directory / "python.exe", directory / "READY"
    if not executable.is_file() or not ready.is_file():
        raise Blocked("Prepared MAG Python is missing. Its installation must be completed before this check.")
    if directory.is_symlink() or executable.is_symlink() or ready.is_symlink():
        raise Blocked("Prepared Python must use regular project files")
    if ready.read_text(encoding="utf-8").strip() != signature:
        raise Blocked("Prepared MAG Python signature mismatch")
    return executable


def run_check(executable, relative, run_directory):
    script = ROOT / relative
    if not script.is_file():
        raise Blocked("New component check is missing: " + relative)
    env = dict(os.environ)
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               MAG_PREPARATION_DIRECTORY=str(run_directory))
    print("COMMAND:", Path(executable).name, "-I -B -u", relative)
    process = subprocess.Popen(
        [str(executable), "-I", "-B", "-u", str(script)], cwd=ROOT, env=env,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        encoding="utf-8", errors="replace", bufsize=1,
    )
    try:
        for line in process.stdout:
            print(line, end="")
        code = process.wait()
    except BaseException:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
        raise
    finally:
        process.stdout.close()
    print("CHECK_EXIT:", relative, code)
    return {"script": relative, "exit": code,
            "status": "PASS_COMPONENT" if code == 0 else "FAIL"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, help="Explicit already installed Python for maintainer checks")
    parser.add_argument("--profile-only", action="store_true", help="Collect resources only; no checks")
    args = parser.parse_args(argv)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:12]
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    prefix = "study_prepare_" + stamp
    log_path, report_path, archive_path = [logs / (prefix + ext) for ext in (".log", ".json", ".zip")]
    result = {"purpose": "Target resources and new components; not a scientific run",
              "start_utc": now(), "scientific_launch": "BLOCKED",
              "admission_changed": False, "compute_budget": "NOT_DECLARED", "checks": []}
    exit_code, status = 1, "FAIL"
    with log_path.open("x", encoding="utf-8", newline="\n") as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
            print("PURPOSE:", result["purpose"])
            print("START_UTC:", result["start_utc"])
            print("LOG:", log_path.relative_to(ROOT).as_posix())
            try:
                result["machine"] = machine_profile()
                print("MACHINE:", json.dumps(result["machine"], ensure_ascii=False))
                result["git_head"] = query(["git", "rev-parse", "HEAD"])
                print("GIT_HEAD:", result["git_head"])
                result["tracked_worktree_changes"] = bool(query([
                    "git", "status", "--porcelain=v1", "--untracked-files=no",
                ]))
                print("TRACKED_WORKTREE_CHANGES:", result["tracked_worktree_changes"])
                if args.profile_only:
                    status, exit_code = "PROFILE_ONLY", 0
                else:
                    result["source_sha256"] = {}
                    for relative in (*CHECKS, *COMPONENTS, "scripts/prepare_study.py"):
                        path = ROOT / relative
                        if not path.is_file():
                            raise Blocked("New component or dependency is missing: " + relative)
                        result["source_sha256"][relative] = hashlib.sha256(path.read_bytes()).hexdigest()
                    if args.python:
                        executable = args.python.resolve(strict=True)
                    elif os.name == "nt":
                        executable = installed_python()
                    else:
                        raise Blocked("Default target is Windows. Maintainer: supply --python explicitly.")
                    version_probe = "\n".join([
                        "import sys,json,numpy,scipy,importlib.metadata as metadata",
                        "observed={}",
                        "for name in ('torch','lightgbm','pyarrow','recbole','pandas','transformers','tokenizers','lightfm','dgl','torch-geometric'):",
                        "    try: observed[name]=metadata.version(name)",
                        "    except metadata.PackageNotFoundError: observed[name]=None",
                        "print(json.dumps({'python':sys.version.split()[0],'numpy':numpy.__version__,'scipy':scipy.__version__,'optional_distributions':observed}))",
                    ])
                    versions = query([str(executable), "-I", "-B", "-c", version_probe])
                    result["runtime"] = json.loads(versions)
                    print("RUNTIME:", versions)
                    with tempfile.TemporaryDirectory(prefix="study_prepare_", dir=logs) as temporary:
                        for relative in CHECKS:
                            result["checks"].append(run_check(executable, relative, Path(temporary)))
                    exit_code = 0 if all(item["exit"] == 0 for item in result["checks"]) else 1
                    status = "PASS_COMPONENTS" if exit_code == 0 else "FAIL"
            except Blocked as error:
                status, exit_code = "BLOCKED", 2
                result["error"] = str(error)
                print("ERROR:", error)
            except KeyboardInterrupt:
                status, exit_code = "INTERRUPTED", 130
                result["error"] = "Interrupted by operator"
                print("ERROR:", result["error"])
            except Exception as error:
                result["error"] = type(error).__name__ + ": " + str(error)
                print("ERROR:", result["error"])
            result.update(finish_utc=now(), status=status, exit=exit_code)
            with report_path.open("x", encoding="utf-8", newline="\n") as stream:
                json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
            print("SCIENTIFIC_LAUNCH: BLOCKED; 122/122 joint admission retained")
            print("FINISH_UTC:", result["finish_utc"])
            print("STATUS:", status, "EXIT:", exit_code)
            print("REPORT:", report_path.relative_to(ROOT).as_posix())
            print("SEND_ARCHIVE:", archive_path.relative_to(ROOT).as_posix())
    try:
        with zipfile.ZipFile(archive_path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.write(log_path, log_path.name)
            archive.write(report_path, report_path.name)
    except Exception as error:
        result.update(status="FAIL", exit=1,
                      archive_error=type(error).__name__, finish_utc=now())
        # This is the report created by this invocation, never an older receipt.
        with report_path.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        with log_path.open("a", encoding="utf-8") as log:
            message = "ARCHIVE_ERROR: " + type(error).__name__ + "; STATUS: FAIL EXIT: 1\n"
            print(message, end="")
            log.write(message)
            message = "SEND_LOG: " + log_path.relative_to(ROOT).as_posix() + "\n"
            print(message, end="")
            log.write(message)
        return 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
