"""Local preflight and OS-isolated transport. Diagnostics contain no training rows."""

from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from boot import need, read, sha, now
from windows_isolation import isolated

GIB = 2**30


def resources(state, initial=False):
    for path in (state, Path(tempfile.gettempdir())):
        need(shutil.disk_usage(path).free >= (4 if initial else 1) * GIB, "DISK_RESERVE")
    if os.name == "nt":
        memory = (ctypes.c_ulonglong * 8)()
        memory[0] = ctypes.sizeof(memory)
        need(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)), "MEMORY_STATUS")
        need(memory[2] >= (3 if initial else 1) * GIB, "RAM_RESERVE")
        return dict(available_bytes=memory[2], disk_bytes=shutil.disk_usage(state).free)
    return {}


def run_worker(state, deny, stop, *, method=None, params=None, seed=None, view=None):
    resources(state, True)
    with tempfile.TemporaryDirectory(dir=state) as folder:
        env = dict(
            os.environ,
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
            CUDA_VISIBLE_DEVICES="",
            HOME=folder,
            TMPDIR=folder,
        )
        request = dict(deny=list(map(str, deny)), method=method, params=params, seed=seed, bytes=8 * GIB)
        need(deny and all(p.resolve() == p and p.is_file() for p in deny), "MISSING_PRIVATE_PROBE")
        if view:
            request["shape"] = [len(view["users"]), len(view["items"])]
            need(40 * len(view["items"]) ** 2 <= 8 * GIB, "CATALOG_MEMORY")
        with (
            isolated(Path(__file__).with_name("release_worker.py"), folder, env, request) as proc,
            ThreadPoolExecutor(1) as pipe,
        ):
            payload = json.dumps(request).encode() + b"\n" + (view["train"] if view else b"")
            transfer = pipe.submit(proc.communicate, payload)
            try:
                while True:
                    if stop():
                        raise InterruptedError
                    resources(state)
                    try:
                        data, _ = transfer.result(timeout=0.5)
                        break
                    except TimeoutError:
                        if transfer.done():
                            raise
                need(proc.returncode == 0, "ISOLATED_FIT_FAILED")
            finally:
                if proc.poll() is None:
                    proc.kill()
    body = json.loads(data)
    expected = (
        body["mode"].startswith("landlock-")
        if sys.platform == "linux"
        else body["mode"] == "appcontainer-no-capabilities"
    )
    need(expected and body["denied"] == len(deny) and 0 < body["peak_bytes"] <= 8 * GIB, "WORKER_LIMITS")
    return body


def startup(root, state, release):
    result = dict(ready=False, status="PENDING_NATIVE", started=now())
    if sys.platform != "win32":
        return result
    try:
        from check_q10_windows import git, installed_python, ordinary_file, safe_relative
        import fetch_data
        import zipfile

        result.update(resources(state, True))
        py, runtime = installed_python(root)
        need(py.resolve() == Path(sys.executable).resolve(), "RUNTIME_MISMATCH")
        for name, expected in read(root / "MAG_REAL/scripts/original.json").items():
            if name.startswith("runtime/") and not name.endswith("._pth"):
                need(sha(py.parent / Path(name).name) == expected, "EMBEDDED_RUNTIME_CHANGED")
        need(
            (py.parent / "python313._pth").read_text().splitlines()
            == ["python313.zip", ".", "Lib/site-packages", "import site"],
            "RUNTIME_PATHS",
        )
        result.update(
            commit=git(root, "rev-parse", "HEAD"),
            runtime_signature=runtime,
            manifest_sha256=sha(root / "SHA256SUMS"),
        )
        need(not git(root, "status", "--porcelain", "--untracked-files=no"), "TRACKED_CHANGES")
        for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            need(sha(ordinary_file(root, safe_relative(line[66:]))) == line[:64], "SHIPMENT_CHANGED")
        archive = release.archive
        need(archive.resolve() == archive, "ARCHIVE_PATH")
        archive.parent.mkdir(parents=True, exist_ok=True)
        if not archive.exists():
            fetch_data.resolve(
                "ML1.zip",
                read(root / "checked/inputs.json"),
                archive.parent,
                [root / "mag8/cache", root.parent / "data/mag_verified_cache"],
                True,
                None,
            )
        need(
            archive.resolve() == archive and sha(archive) == release.protocol["source"]["sha256"],
            "ML1_ARCHIVE",
        )
        with zipfile.ZipFile(archive) as z:
            need(b"USAGE LICENSE" in z.read("ml-1m/README"), "ML1_LICENSE")
        result.update(
            license="GroupLens research only / attribution / no redistribution", source=sha(archive)
        )
        with tempfile.TemporaryDirectory(dir=state) as temp:
            deny = [Path(temp) / name for name in ("derived", "truth", "results", "cache")]
            for p in deny:
                p.write_bytes(b"private")
            result["isolation"] = run_worker(state, [archive, state / "thesis.sqlite3", *deny], lambda: False)
        need(
            (result["isolation"]["numpy"], result["isolation"]["scipy"]) == ("2.2.6", "1.15.3"),
            "NUMERIC_VERSION",
        )
        result.update(ready=True, status="PASS_NATIVE_RELEASE", release=release.signature)
        release.native = result.copy()
    except Exception as exc:
        code = str(exc)
        result["status"] = code if code.isidentifier() and code.isupper() else type(exc).__name__
        result["winerror"] = getattr(exc, "winerror", None)
    result["finished"] = now()
    print("RELEASE_PREFLIGHT", json.dumps(result), flush=True)
    return result
