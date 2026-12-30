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
import uuid, hashlib, subprocess, weakref
from windows_isolation import isolated, api, check, P
from native_diagnostics import step, diagnostic, presence, temporary, cleanup

# Only this process can authorize an executor, and only after its own probe.
_live = weakref.WeakKeyDictionary()


def digest(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def context():
    keys = {"SYSTEMROOT", "WINDIR", "LOCALAPPDATA", "TEMP", "TMP", "USERPROFILE", "PATH"}
    return (
        os.getpid(),
        sys.executable,
        sys.version,
        tuple(sorted((k.upper(), v) for k, v in os.environ.items() if k.upper() in keys)),
    )


def current(release):
    item = _live.get(release)
    return bool(
        item
        and release.native
        and item == (context(), digest(release.native))
        and release.native["protocol_sha256"] == release.protocol_sha256
        and release.native["source"] == release.protocol["source"]["sha256"]
        and release.native["release"] == release.signature
    )


def check_version(release):
    from check_q10_windows import git, installed_python
    from full_study_release import verify_selected

    root = release.root
    need(current(release), "STALE_NATIVE_RECEIPT")
    receipt = release.native
    need(
        sha(root / "SHA256SUMS") == receipt["manifest_sha256"]
        and git(root, "rev-parse", "HEAD") == receipt["commit"],
        "VERSION_CHANGED",
    )
    verify_selected(root, release.manifest)
    py, runtime = installed_python(root)
    need(
        py.resolve() == Path(sys.executable).resolve() and runtime == receipt["runtime_signature"],
        "RUNTIME_MISMATCH",
    )


GIB = 2**30


def resources(state, initial=False):
    for path in (state, Path(tempfile.gettempdir())):
        need(shutil.disk_usage(path).free >= (4 if initial else 1) * GIB, "DISK_RESERVE")
    if os.name == "nt":
        memory = (ctypes.c_ulonglong * 8)()
        memory[0] = ctypes.sizeof(memory)
        check(
            api("kernel32", "GlobalMemoryStatusEx", ctypes.c_int, [P])(ctypes.byref(memory)),
            "GlobalMemoryStatusEx",
        )
        need(memory[2] >= (3 if initial else 1) * GIB, "RAM_RESERVE")
        return dict(available_bytes=memory[2], disk_bytes=shutil.disk_usage(state).free)
    return {}


def run_worker(state, deny, stop, *, method=None, params=None, seed=None, view=None):
    resources(state, True)
    with temporary(dir=state) as folder:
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
            n, m = request["shape"]
            need(n <= 140000 and m <= 27000 and len(view["train"]) <= 20_000_263 * 12, "CATALOG_MEMORY")
            if method == "EASE":
                from ease_disk import requirements

                estimate = requirements(n, m, len(view["train"]) // 12, 8 * GIB)
                need(shutil.disk_usage(state).free >= estimate["free_required"], "EASE_DISK")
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
                if proc.returncode:
                    exc = subprocess.CalledProcessError(proc.returncode, "worker")
                    if data and len(data) < 16384:
                        try:
                            exc.child = json.loads(data)["failure"]
                        except (ValueError, TypeError, KeyError):
                            pass
                    diagnostic(exc, "process", "worker_exit")
                    raise exc
            finally:
                if proc.poll() is None:
                    cleanup(proc.kill)
    with step("worker", "read_receipt"):
        body = json.loads(data)
    expected = (
        body["mode"].startswith("landlock-")
        if sys.platform == "linux"
        else body["mode"] == "appcontainer-no-capabilities"
    )
    need(expected and body["denied"] == len(deny) and 0 < body["peak_bytes"] <= 8 * GIB, "WORKER_LIMITS")
    return body


def _installation(root, result):
    from check_q10_windows import git, installed_python, ordinary_file, safe_relative

    with step("installation", "git_revision"):
        result.update(commit=git(root, "rev-parse", "HEAD"), manifest_sha256=sha(root / "SHA256SUMS"))
    with step("installation", "embedded_python"):
        py, runtime = installed_python(root)
        result["runtime_signature"] = runtime
        need(py.resolve() == Path(sys.executable).resolve(), "RUNTIME_MISMATCH")
        for name, expected in read(root / "MAG_REAL/scripts/original.json").items():
            if name.startswith("runtime/") and not name.endswith("._pth"):
                need(sha(py.parent / Path(name).name) == expected, "EMBEDDED_RUNTIME_CHANGED")
        need(
            (py.parent / "python313._pth").read_text().splitlines()
            == ["python313.zip", ".", "Lib/site-packages", "import site"],
            "RUNTIME_PATHS",
        )
    with step("installation", "shipment"):
        need(not git(root, "status", "--porcelain", "--untracked-files=no"), "TRACKED_CHANGES")
        for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            need(sha(ordinary_file(root, safe_relative(line[66:]))) == line[:64], "SHIPMENT_CHANGED")


def _source(root, release):
    import fetch_data, zipfile

    archive = release.archive
    profile = release.protocol["block"][1]
    name = profile + ".zip"
    need(archive.name == name, "SOURCE_PROFILE")
    need(archive.resolve() == archive, "ARCHIVE_PATH")
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        registry = read(root / "checked/inputs.json")
        registry["repack"].pop(name, None)  # Only the registered exact archive is eligible.
        fetch_data.resolve(
            name,
            registry,
            archive.parent,
            [root / "mag8/cache", root.parent / "data/mag_verified_cache"],
            True,
            None,
        )
    need(
        archive.resolve() == archive and sha(archive) == release.protocol["source"]["sha256"],
        "SOURCE_ARCHIVE",
    )
    with zipfile.ZipFile(archive) as z:
        if profile in ("ML1", "ML20"):
            key = "ml-1m/ratings.dat" if profile == "ML1" else "ml-20m/ratings.csv"
            need(
                z.namelist().count(key) == 1 and release.protocol["license"].startswith("GroupLens"),
                "MOVIE_SOURCE",
            )
            return sha(archive)
        need(
            z.namelist() == ["online_retail_II.xlsx"] and release.protocol["license"] == "CC BY 4.0",
            "OR_LICENSE_OR_MEMBER",
        )
        with z.open("online_retail_II.xlsx") as book:
            need(
                hashlib.file_digest(book, "sha256").hexdigest() == release.protocol["xlsx_sha256"],
                "OR_WORKBOOK",
            )
    return sha(archive)


def _windows():
    return sys.platform == "win32"


def startup(root, state, release, environment):
    _live.pop(release, None)
    release.native = None
    result = dict(
        run_id=uuid.uuid4().hex,
        ready=False,
        status="PENDING_NATIVE",
        started=now(),
        protocol_sha256=release.protocol_sha256,
        release=release.signature,
        variables=presence(os.environ),
        release_id=release.release_id,
    )
    if not _windows():
        return result
    try:
        _installation(root, result)
        result["environment_sha256"] = digest(
            dict(environment, code=release.signature, runtime=result["runtime_signature"])
        )
        with step("resources", "disk_memory"):
            result.update(resources(state, True))
            if "EASE" in release.methods:
                from ease_disk import requirements

                p = release.protocol
                plans = [
                    requirements(c["train_users"], c["catalog"], sum(p["pins"]["counts"][:i]), 8 * GIB)
                    for i, c in enumerate([p["coverage"]["validation"], p["coverage"]["test"]], 1)
                ]
                result["storage_plan"] = plans
                need(
                    shutil.disk_usage(state).free >= max(x["free_required"] for x in plans) + 2 * GIB,
                    "EASE_DISK",
                )
        with step("source", "verify_archive"):
            result.update(
                source=_source(root, release),
                license=release.protocol["license"],
            )
        with step("isolation", "private_probes"), temporary(dir=state) as temp:
            deny = [Path(temp) / name for name in ("derived", "truth", "results", "cache")]
            for p in deny:
                p.write_bytes(b"private")
            with step("isolation", "run_worker"):
                result["isolation"] = run_worker(
                    state, [release.archive, state / "thesis.sqlite3", *deny], lambda: False
                )
            probe = result["isolation"]
            need(
                probe["denied"] == 6 and (probe["numpy"], probe["scipy"]) == ("2.2.6", "1.15.3"),
                "NUMERIC_VERSION",
            )
            if sys.platform == "win32":
                need(probe["mode"] == "appcontainer-no-capabilities", "WORKER_NOT_APPCONTAINER")
        result.update(
            ready=True,
            status="PASS_NATIVE_RELEASE" if sys.platform == "win32" else "ENGINEERING_FIXTURE",
            finished=now(),
        )
        _live[release] = (context(), digest(result))
        release.native = result
    except Exception as exc:
        _live.pop(release, None)
        item = diagnostic(exc, "preflight", "startup")
        code = item["description"]
        result.update(
            ready=False,
            status=code if code.isidentifier() and code.isupper() else item["type"],
            winerror=item["winerror"],
            failure=item,
            finished=now(),
        )
    print("RELEASE_PREFLIGHT", json.dumps(result), flush=True)
    return result
