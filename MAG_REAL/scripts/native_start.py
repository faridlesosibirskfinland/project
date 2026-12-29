"""One Windows startup. Component evidence cannot qualify a scientific release."""

import json
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile

from boot import now, read, sha, need


def matches(row, commit, manifest, runtime):
    from check_r01_windows import LIBRARY_CHECKS

    return (
        row.get("component_profile") == "R01_LIBRARY_FOUR"
        and row.get("commit") == commit
        and row.get("manifest_sha256") == manifest
        and row.get("runtime_signature") == runtime
        and row.get("status") == "PASS_NATIVE_COMPONENTS"
        and row.get("exit") == 0
        and row.get("child_exit") == 0
        and row.get("mode") == "NATIVE_WINDOWS"
        and row.get("source_unchanged") is True
        and row.get("isolated_copy_cleanup") == "COMPLETE"
        and row.get("completed_controls") == [dict(path=n, exit=0) for n in LIBRARY_CHECKS]
        and row.get("component_methods") == ["NeuMF", "RecVAE", "DiffRec", "NGCF"]
        and row.get("runtime", {}).get("recbole") == "1.2.1"
        and row.get("runtime", {}).get("platform") == "Windows"
    )


def library_receipt(root, commit, manifest, runtime):
    for path in sorted((root / "logs").glob("r01_windows_*.json"), reverse=True):
        if path.is_symlink() or path.stat().st_size > 100000:
            continue
        try:
            row = read(path)
            if matches(row, commit, manifest, runtime):
                return dict(
                    receipt=path.name,
                    sha256=sha(path),
                    runtime=row["runtime"],
                    checks=row["completed_controls"],
                    status=row["status"],
                )
        except (OSError, ValueError, AttributeError, TypeError):
            continue


def startup(root):
    from check_q10_windows import git, installed_python, ordinary_file, safe_relative

    result = dict(ready=False, status="NATIVE_CHECK_FAILED", started=now())
    try:
        from mpd_contract import inspect_local
        result["mpd"] = inspect_local(root)
        result["free_disk_bytes"] = shutil.disk_usage(root).free
        if sys.platform == "win32":
            import ctypes
            memory = (ctypes.c_ulonglong * 8)()
            memory[0] = ctypes.sizeof(memory)
            need(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)), "MEMORY_STATUS")
            result["ram_bytes"], result["available_bytes"] = memory[1], memory[2]
        commit = git(root, "rev-parse", "HEAD")
        manifest = sha(root / "SHA256SUMS")
        py, runtime = installed_python(root)
        result.update(commit=commit, manifest_sha256=manifest, runtime_signature=runtime)
        need(py.resolve() == Path(sys.executable).resolve(), "RUNTIME_MISMATCH")
        need(not git(root, "status", "--porcelain", "--untracked-files=no"), "TRACKED_CHANGES")
        for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            need(sha(ordinary_file(root, safe_relative(line[66:]))) == line[:64], "SHIPMENT_CHANGED")
        receipt = library_receipt(root, commit, manifest, runtime)
        if not receipt:
            command = [
                str(py),
                "-I",
                "-B",
                "-X",
                "utf8",
                "-u",
                str(root / "scripts/check_r01_windows.py"),
                "--library",
            ]
            result["check_exit"] = subprocess.call(command, cwd=root)
            need(result["check_exit"] == 0, "R01_LIBRARY_CHECK_FAILED")
            receipt = library_receipt(root, commit, manifest, runtime)
        need(receipt, "R01_LIBRARY_RECEIPT_MISSING")
        result["components"] = receipt
        # Probe access without exposing real student records to a diagnostic worker.
        with tempfile.TemporaryDirectory(dir=root / "logs") as folder:
            probes = [Path(folder) / name for name in ("target", "cache", "archive", "database")]
            for path in probes:
                path.write_bytes(b"access probe")
            request = dict(
                method="PriorCTR",
                params={},
                seed=0,
                sizes=[],
                numbers=0,
                count=1,
                deny=list(map(str, probes)),
            )
            from ctr_study import worker
            with worker(request) as (_, _, mode):
                result["access_probe"] = mode
                need(mode == "appcontainer-no-capabilities", "ACCESS_PROBE")
        result.update(ready=True, status="COMPONENTS_ONLY")
    except Exception as error:
        code = str(error)
        result["status"] = code if code.isidentifier() and code.isupper() else type(error).__name__
    result["finished"] = now()
    print("NATIVE_COMPONENTS", json.dumps(result, ensure_ascii=True), flush=True)
    return result
