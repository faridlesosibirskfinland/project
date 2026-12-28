#!/usr/bin/env python3
"""Bounded, real TRAIN-only CPU timing jobs using existing ranking_core.

No network, package installation, held-out metrics or scientific admission.
The source-order prefix and first-seen caps are a calibration recipe only.
The service cutoff is windows.json end minus 60 days, NOT an approved study
window. All recipe values are supplied in the immutable job JSON.

CLI: --job FILE --result FILE --stop-file FILE [--source-receipt FILE]
Only a completed job publishes result JSON. Errors emit JSONL to stdout and
exit 130 (stop), 124 (time), 137 (memory), or 1 (failure). Existing ItemKNN and
EASE cannot stop inside their native linear-algebra calls; the queue must also
enforce a process timeout. RSS observations and allocation estimates are not
an operating-system memory limit. A job restarts as a whole after interruption.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import tempfile
import threading
import time
import zipfile


ROOT = Path(__file__).resolve().parents[1]
METHODS = {"MostPopular", "ItemKNN", "iALS", "EASE", "BPR-MF"}
_runtime_threads = None
_emit_lock = threading.Lock()


class PilotError(RuntimeError):
    def __init__(self, status, code):
        super().__init__(code)
        self.status, self.code = status, code
        self.exit_code = {"INTERRUPTED": 130, "TIMEOUT": 124, "RESOURCE_LIMIT": 137,
                          "FAILED": 1}[status]


def require(condition, code):
    if not condition:
        raise PilotError("FAILED", code)


def emit(event, **details):
    with _emit_lock:
        print(json.dumps(dict(event=event, **details), ensure_ascii=False,
                         sort_keys=True, allow_nan=False), flush=True)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=path.name + ".", suffix=".tmp",
                                         dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(canonical(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def validate_job(job):
    keys = {"schema", "job_id", "profile", "source_sha256", "method",
            "prefix_train_events", "max_users", "max_items", "positive_rating",
            "selection", "cutoff_policy", "cutoff_timestamp", "params", "requests", "limits"}
    require(isinstance(job, dict) and set(job) == keys, "JOB_KEYS")
    require(job["schema"] == "MAG_PILOT_JOB_1", "JOB_SCHEMA")
    require(isinstance(job["job_id"], str) and
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}", job["job_id"]), "JOB_ID")
    require(job["profile"] in {"ML1", "ML20"} and job["method"] in METHODS, "JOB_METHOD_PROFILE")
    require(isinstance(job["source_sha256"], str) and
            re.fullmatch(r"[0-9a-f]{64}", job["source_sha256"]), "JOB_SOURCE_SHA")
    for name in ("prefix_train_events", "max_users", "max_items"):
        require(type(job[name]) is int and 0 < job[name] <= 1000000, "JOB_" + name.upper())
    require(job["selection"] == "source_order_train_prefix_first_seen_caps", "JOB_SELECTION")
    require(job["cutoff_policy"] == "calibration_windows_end_minus_60_days" and
            type(job["cutoff_timestamp"]) is int, "JOB_CUTOFF")
    require(type(job["positive_rating"]) in (int, float) and
            0 < job["positive_rating"] <= 5, "JOB_POSITIVE_RATING")
    params = job["params"]
    require(isinstance(params, dict) and set(params) ==
            {"seed", "k", "rank", "alpha", "reg", "steps", "lr"}, "JOB_PARAMS")
    for name, lower, upper in (("seed", 0, 2**32-1), ("k", 1, 1000000),
                               ("rank", 1, 1024), ("steps", 1, 1000)):
        require(type(params[name]) is int and lower <= params[name] <= upper, "PARAM_" + name.upper())
    for name in ("alpha", "reg", "lr"):
        require(type(params[name]) in (int, float) and math.isfinite(params[name]) and
                (params[name] >= 0 if name == "alpha" else params[name] > 0), "PARAM_" + name.upper())
    requests = job["requests"]
    require(isinstance(requests, dict) and set(requests) ==
            {"count", "warmup", "repeats", "seed", "top_k"}, "JOB_REQUESTS")
    for name, lower, upper in (("count", 1, 100000), ("warmup", 0, 100000),
                               ("repeats", 1, 100), ("seed", 0, 2**32-1), ("top_k", 1, 1000000)):
        require(type(requests[name]) is int and lower <= requests[name] <= upper,
                "REQUEST_" + name.upper())
    require(requests["count"] * requests["repeats"] <= 1000000, "REQUEST_TOTAL")
    limits = job["limits"]
    require(isinstance(limits, dict) and set(limits) ==
            {"seconds", "rss_bytes", "model_bytes", "reserve_bytes", "threads", "rss_poll_seconds"},
            "JOB_LIMITS")
    for name in ("seconds", "rss_poll_seconds"):
        require(type(limits[name]) in (float, int) and math.isfinite(limits[name]) and
                limits[name] > 0, "LIMIT_" + name.upper())
    require(0.01 <= limits["rss_poll_seconds"] <= 5, "LIMIT_RSS_POLL")
    for name in ("rss_bytes", "model_bytes", "reserve_bytes", "threads"):
        require(type(limits[name]) is int and limits[name] > 0, "LIMIT_" + name.upper())
    require(limits["threads"] <= 64 and limits["reserve_bytes"] < limits["rss_bytes"],
            "LIMIT_RANGE")
    return job


def rss_snapshot():
    """Current and kernel-reported peak RSS, using only the standard library."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in
                ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                 "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                 "PagefileUsage", "PeakPagefileUsage")]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo")
        return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize), "Windows WorkingSet"
    if sys.platform.startswith("linux"):
        import resource
        current = int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
        return current, peak, "Linux statm/getrusage"
    raise PilotError("FAILED", "RSS_PLATFORM_UNSUPPORTED")


class Monitor:
    def __init__(self, limits, stop_file, *, clock=time.perf_counter, rss=rss_snapshot):
        self.limits, self.stop_file = limits, Path(stop_file)
        self.clock, self.rss = clock, rss
        self.started = clock()
        self.error = None
        self.current = self.peak_sampled = self.peak_kernel = 0
        self.samples = 0
        self.last_poll = float("-inf")
        self.method = ""
        self.ended = threading.Event()
        self.thread = None
        self.phase = "start"

    def check(self, *, force=False):
        if self.error is not None:
            raise self.error
        now = self.clock()
        if now - self.started >= self.limits["seconds"]:
            raise PilotError("TIMEOUT", "TIME_LIMIT")
        # BPR calls stop once per interaction. Do not query the OS millions of
        # times; the watchdog samples independently at the explicit interval.
        if not force and now - self.last_poll < self.limits["rss_poll_seconds"]:
            return
        self.last_poll = now
        if self.stop_file.exists():
            raise PilotError("INTERRUPTED", "STOP_FILE")
        try:
            current, peak, method = self.rss()
        except PilotError:
            raise
        except Exception as error:
            raise PilotError("FAILED", "RSS_UNAVAILABLE_" + type(error).__name__) from error
        self.current, self.method = current, method
        self.peak_sampled = max(self.peak_sampled, current)
        self.peak_kernel = max(self.peak_kernel, peak)
        self.samples += 1
        if max(current, peak) > self.limits["rss_bytes"]:
            raise PilotError("RESOURCE_LIMIT", "RSS_LIMIT")

    def stop(self):
        try:
            self.check()
        except PilotError as error:
            self.error = error
            return True
        return False

    def guard(self, estimate, code, *, model=False):
        self.check(force=True)
        if (model and estimate > self.limits["model_bytes"]) or (
                self.current + estimate + self.limits["reserve_bytes"] > self.limits["rss_bytes"]):
            raise PilotError("RESOURCE_LIMIT", code)

    def start(self):
        self.check()

        def watch():
            last_heartbeat = self.clock()
            while not self.ended.wait(self.limits["rss_poll_seconds"]):
                if self.stop():
                    return
                if self.clock() - last_heartbeat >= 10:
                    last_heartbeat = self.clock()
                    emit("progress", phase=self.phase, wall_seconds=last_heartbeat-self.started,
                         current_rss_bytes=self.current, kernel_peak_rss_bytes=self.peak_kernel)

        self.thread = threading.Thread(target=watch, name="pilot-rss", daemon=True)
        self.thread.start()

    def close(self):
        self.ended.set()
        if self.thread is not None:
            self.thread.join()

    def report(self):
        return dict(method=self.method, current_bytes=self.current,
                    sampled_peak_bytes=self.peak_sampled, kernel_peak_bytes=self.peak_kernel,
                    samples=self.samples, poll_seconds=self.limits["rss_poll_seconds"],
                    configured_limit_bytes=self.limits["rss_bytes"],
                    reserve_bytes=self.limits["reserve_bytes"], os_hard_limit=False)


def identity(path):
    st = path.stat()
    return dict(device=st.st_dev, inode=st.st_ino, size=st.st_size,
                mtime_ns=st.st_mtime_ns, ctime_ns=st.st_ctime_ns)


def source_info(root, job):
    registry = json.loads((root / "checked/inputs.json").read_text(encoding="utf-8"))
    windows = json.loads((root / "MAG_REAL/science/windows.json").read_text(encoding="utf-8"))
    profile, filename = job["profile"], job["profile"] + ".zip"
    meta = registry["files"][filename]
    window = windows[profile]
    require(registry["profiles"][profile] == [filename], "REGISTRY_PROFILE")
    require(meta["sha"] == window["sha256"] == job["source_sha256"], "SOURCE_PIN_MISMATCH")
    require(job["cutoff_timestamp"] == window["end"] - 60 * 86400, "CUTOFF_PIN_MISMATCH")
    path = root / "data/mag_verified_cache" / filename
    require(path.is_file() and not path.is_symlink() and
            path.resolve().is_relative_to(root.resolve()), "SOURCE_CACHE_MISSING_OR_UNSAFE")
    require(path.stat().st_size == meta["size"], "SOURCE_SIZE_CHANGED")
    return path, meta, window


def verify_source(path, meta, job, monitor, receipt_path):
    initial = identity(path)
    binding = dict(schema="MAG_PILOT_SOURCE_1", profile=job["profile"],
                   path=str(path.resolve()), expected_sha256=meta["sha"],
                   size=meta["size"], identity=initial,
                   verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    reused = False
    if receipt_path is not None and Path(receipt_path).is_file():
        try:
            receipt = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
            reused = all(receipt.get(k) == v for k, v in binding.items()) and \
                receipt.get("verified_sha256") == meta["sha"]
        except (ValueError, OSError):
            reused = False
    monitor.check()
    if not reused:
        digest, read_bytes = hashlib.sha256(), 0
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                monitor.check()
                digest.update(chunk)
                read_bytes += len(chunk)
                if read_bytes % (32 * 1024 * 1024) == 0:
                    emit("progress", phase="verify", bytes=read_bytes, expected_bytes=meta["size"])
        require(digest.hexdigest() == meta["sha"] and read_bytes == meta["size"], "SOURCE_SHA_CHANGED")
        require(identity(path) == initial, "SOURCE_CHANGED_DURING_HASH")
        if receipt_path is not None:
            atomic_json(receipt_path, dict(binding, verified_sha256=digest.hexdigest(), verified_utc=utc()))
    require(identity(path) == initial, "SOURCE_CHANGED_BEFORE_READ")
    return initial, reused


def raw_ratings(path, profile):
    member = "ml-1m/ratings.dat" if profile == "ML1" else "ml-20m/ratings.csv"
    with zipfile.ZipFile(path) as archive:
        require(archive.namelist().count(member) == 1, "RATINGS_MEMBER")
        with archive.open(member) as binary, io.TextIOWrapper(binary, encoding="utf-8", newline="") as stream:
            if profile == "ML1":
                rows = (line.rstrip("\r\n").split("::") for line in stream)
            else:
                rows = csv.reader(stream)
                require(next(rows, None) == ["userId", "movieId", "rating", "timestamp"], "RATINGS_HEADER")
            for row in rows:
                require(len(row) == 4, "RATINGS_ROW")
                yield row


def load_train_prefix(path, job, monitor, expected_identity):
    require(identity(path) == expected_identity, "SOURCE_CHANGED_BEFORE_READ")
    events, users, items = [], set(), set()
    counts = dict(source_rows_read=0, after_cutoff=0, train_prefix_events=0,
                  accepted_events=0, excluded_by_caps=0, positive_events=0)
    fingerprint = hashlib.sha256()
    exhausted = True
    rows = raw_ratings(path, job["profile"])
    try:
        for row in rows:
            if counts["source_rows_read"] % 4096 == 0:
                monitor.check()
            counts["source_rows_read"] += 1
            timestamp = int(row[3])
            if timestamp >= job["cutoff_timestamp"]:
                counts["after_cutoff"] += 1
                continue
            user, item, rating = int(row[0]), int(row[1]), float(row[2])
            require(user > 0 and item > 0 and math.isfinite(rating) and 0 < rating <= 5,
                    "RATING_VALUE")
            counts["train_prefix_events"] += 1
            if user not in users and len(users) < job["max_users"]:
                users.add(user)
            if item not in items and len(items) < job["max_items"]:
                items.add(item)
            if user in users and item in items:
                positive = rating >= job["positive_rating"]
                events.append((timestamp, user, item, positive))
                counts["accepted_events"] += 1
                counts["positive_events"] += int(positive)
                fingerprint.update(canonical([timestamp, user, item, positive]) + b"\n")
            else:
                counts["excluded_by_caps"] += 1
            if counts["train_prefix_events"] % 100000 == 0:
                emit("progress", phase="load", **counts)
            if counts["train_prefix_events"] == job["prefix_train_events"]:
                exhausted = False
                break
    finally:
        rows.close()
    monitor.check()
    require(identity(path) == expected_identity, "SOURCE_CHANGED_DURING_READ")
    require(events and counts["positive_events"] > 0, "NO_POSITIVE_TRAIN")
    counts.update(prefix_requested=job["prefix_train_events"],
                  prefix_satisfied=counts["train_prefix_events"] == job["prefix_train_events"],
                  source_reader_exhausted=exhausted,
                  selected_user_cap_entries=len(users), selected_item_cap_entries=len(items))
    return events, counts, fingerprint.hexdigest()


def runtime(threads):
    global _runtime_threads
    if _runtime_threads is None:
        require("numpy" not in sys.modules and "scipy" not in sys.modules,
                "RUNTIME_PRELOADED_THREADS_UNCONTROLLED")
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[name] = str(threads)
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        sys.path.insert(0, str(ROOT / "MAG_REAL/scripts"))
        _runtime_threads = threads
    require(_runtime_threads == threads, "THREAD_CHANGE_REQUIRES_NEW_PROCESS")
    import numpy as np
    import scipy
    import ranking_core
    return np, scipy, ranking_core


def matrix_fingerprint(x, np):
    digest = hashlib.sha256(canonical(list(x.shape)))
    for values, dtype in ((x.indptr, "<i8"), (x.indices, "<i8"), (x.data, "<f8")):
        digest.update(np.asarray(values, dtype=dtype).tobytes())
    return digest.hexdigest()


def model_estimate(name, x, params):
    n, m = x.shape
    csr = x.data.nbytes + x.indices.nbytes + x.indptr.nbytes
    if name == "EASE":
        return 5 * 8 * m * m + 4 * csr + 16 * m
    if name == "ItemKNN":
        return 8 * csr + 128 * m * min(params["k"], m) + 32 * (n + m)
    if name == "iALS":
        return 4 * csr + 32 * (n + m) * params["rank"] + 48 * params["rank"]**2
    if name == "BPR-MF":
        return 4 * csr + 192 * x.nnz + 256 * n + 24 * (n + m) * params["rank"]
    return 2 * csr + 16 * m


def run_job(job, result_path, stop_file, *, root=ROOT, source_receipt=None,
            job_sha256=None, rss=rss_snapshot):
    job = validate_job(job)
    root, result_path = Path(root), Path(result_path)
    require(not result_path.exists(), "RESULT_ALREADY_EXISTS")
    monitor = Monitor(job["limits"], stop_file, rss=rss)
    started_utc = utc()
    timings = {}
    phase = "verify"
    monitor.phase = phase
    try:
        monitor.start()
        emit("phase", phase=phase, state="start", job_id=job["job_id"])
        tick = time.perf_counter()
        source, meta, window = source_info(root, job)
        source_identity, receipt_reused = verify_source(source, meta, job, monitor, source_receipt)
        timings["verify_seconds"] = time.perf_counter() - tick
        emit("phase", phase=phase, state="complete", reused_receipt=receipt_reused)
        phase = "runtime"
        monitor.phase = phase
        tick = time.perf_counter()
        np, scipy, ranking = runtime(job["limits"]["threads"])
        timings["runtime_seconds"] = time.perf_counter() - tick
        monitor.check()
        # Conservative engineering reserve for Python rows, sets and CSR copies.
        load_estimate = (job["prefix_train_events"] * 768 +
                         (job["max_users"] + job["max_items"]) * 128)
        monitor.guard(load_estimate, "TRAIN_ALLOCATION_ESTIMATE")
        phase = "load"
        monitor.phase = phase
        emit("phase", phase=phase, state="start")
        tick = time.perf_counter()
        events, counts, train_sha = load_train_prefix(source, job, monitor, source_identity)
        timings["load_seconds"] = time.perf_counter() - tick
        emit("phase", phase=phase, state="complete", **counts)
        phase = "prepare"
        monitor.phase = phase
        tick = time.perf_counter()
        users, items, x, history = ranking.prepare(events, job["cutoff_timestamp"])
        del events
        monitor.check()
        matrix = dict(users=len(users), items=len(items), nnz=int(x.nnz), history_nnz=int(history.nnz),
                      sha256=matrix_fingerprint(x, np), history_sha256=matrix_fingerprint(history, np))
        estimate = model_estimate(job["method"], x, job["params"])
        monitor.guard(estimate, "MODEL_ALLOCATION_ESTIMATE", model=True)
        timings["prepare_seconds"] = time.perf_counter() - tick
        emit("phase", phase=phase, state="complete", **matrix, model_estimated_bytes=estimate)
        phase = "fit"
        monitor.phase = phase
        emit("phase", phase=phase, state="start", method=job["method"])
        tick = time.perf_counter()
        score = ranking.fit(job["method"], x, **job["params"],
                            max_bytes=job["limits"]["model_bytes"], stop=monitor.stop)
        timings["fit_seconds"] = time.perf_counter() - tick
        monitor.check()
        emit("phase", phase=phase, state="complete", seconds=timings["fit_seconds"])
        phase = "score"
        monitor.phase = phase
        request = job["requests"]
        order = np.random.default_rng(request["seed"]).permutation(len(users))

        def predict(position):
            monitor.check()
            user_index = int(order[position % len(order)])
            predicted = score(user_index)
            require(predicted.shape == (len(items),) and np.isfinite(predicted).all(), "SCORE_VECTOR")
            chosen = ranking.top(predicted, history[user_index].indices, request["top_k"])
            return user_index, predicted, chosen

        emit("phase", phase=phase, state="start", requests=request["count"] * request["repeats"])
        tick = time.perf_counter()
        for i in range(request["warmup"]):
            predict(i)
        timings["warmup_seconds"] = time.perf_counter() - tick
        durations = []
        score_sha, ranking_sha, request_sha = (hashlib.sha256() for _ in range(3))
        tick = time.perf_counter()
        for repeat in range(request["repeats"]):
            for i in range(request["count"]):
                begin = time.perf_counter()
                u, values, chosen = predict(i)
                durations.append(time.perf_counter() - begin)
                score_sha.update(np.asarray(values, dtype="<f8").tobytes())
                ranking_sha.update(np.asarray(chosen, dtype="<i8").tobytes())
                request_sha.update(canonical(users[u]) + b"\n")
            emit("progress", phase=phase, completed_requests=(repeat + 1) * request["count"])
        timings["score_wall_seconds"] = time.perf_counter() - tick
        timings["score_requests_seconds"] = sum(durations)
        timings["request_min_seconds"] = min(durations)
        timings["request_median_seconds"] = float(np.median(durations))
        timings["request_p95_seconds"] = float(np.quantile(durations, 0.95))
        monitor.check(force=True)
        require(identity(source) == source_identity, "SOURCE_CHANGED_BEFORE_RESULT")
        timings["wall_seconds"] = time.perf_counter() - monitor.started
        result = dict(
            schema="MAG_PILOT_RESULT_1", status="COMPLETE", job_id=job["job_id"],
            job_sha256=job_sha256 or hashlib.sha256(canonical(job)).hexdigest(),
            started_utc=started_utc, finished_utc=utc(), recipe=job,
            calibration_only=True, scientific_admission=False, heldout_metrics=False,
            source=dict(profile=job["profile"], path=str(source.relative_to(root)),
                        sha256=meta["sha"], bytes=meta["size"], identity=source_identity,
                        registered_total_rows=window["rows"], checksum_receipt_reused=receipt_reused),
            cutoff=dict(timestamp=job["cutoff_timestamp"], policy=job["cutoff_policy"],
                        approved_scientific_window=False),
            counts=counts, train_prefix_sha256=train_sha, matrix=matrix,
            method=job["method"], params=job["params"],
            effective_params={name: job["params"][name] for name in {
                "MostPopular": (), "ItemKNN": ("k",), "EASE": ("reg",),
                "iALS": ("seed", "rank", "alpha", "reg", "steps"),
                "BPR-MF": ("seed", "rank", "reg", "steps", "lr")}[job["method"]]},
            requests=dict(request, executed=len(durations), warmup_executed=request["warmup"],
                          selection="seeded_user_permutation_repeated", ids_sha256=request_sha.hexdigest(),
                          score_sha256=score_sha.hexdigest(), ranking_sha256=ranking_sha.hexdigest(),
                          timing_scope="predict_validate_rank_plus_cooperative_check",
                          score_wall_includes_fingerprinting=True),
            timings=timings, rss=monitor.report(),
            allocation_estimates=dict(load_bytes=load_estimate, model_bytes=estimate,
                                      guaranteed_upper_bounds=False),
            runtime=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                         platform=platform.platform(), device="cpu", threads_requested=job["limits"]["threads"],
                         thread_control="environment_before_numpy_import"),
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            ranking_core_sha256=hashlib.sha256((ROOT / "MAG_REAL/scripts/ranking_core.py").read_bytes()).hexdigest())
        atomic_json(result_path, result)
        emit("complete", phase="complete", status="COMPLETE", result=str(result_path),
             job_id=job["job_id"], wall_seconds=timings["wall_seconds"])
        return result
    except InterruptedError as error:
        if monitor.error is not None:
            raise monitor.error from error
        raise PilotError("INTERRUPTED", "MODEL_INTERRUPTED") from error
    finally:
        monitor.close()


def capabilities():
    result = dict(schema="MAG_PILOT_CAPABILITIES_1", python=sys.version.split()[0],
                  platform=platform.platform(), cpu_count=os.cpu_count(),
                  gpu_training_tested=False, scientific_admission=False)
    try:
        import torch
        cuda = dict(torch_version=torch.__version__, build_cuda=torch.version.cuda,
                    available=bool(torch.cuda.is_available()), compiled_architectures=torch.cuda.get_arch_list())
        cuda["devices"] = [dict(index=i, name=torch.cuda.get_device_name(i),
                                capability=list(torch.cuda.get_device_capability(i)))
                           for i in range(torch.cuda.device_count())]
        cuda["successful_model_execution_proven"] = False
        result["cuda"] = cuda
    except Exception as error:
        result["cuda"] = dict(available=False, error=type(error).__name__,
                              successful_model_execution_proven=False)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--source-receipt", type=Path)
    parser.add_argument("--capabilities", action="store_true")
    args = parser.parse_args(argv)
    if args.capabilities:
        print(json.dumps(capabilities(), ensure_ascii=False, allow_nan=False), flush=True)
        return 0
    if args.job is None or args.result is None or args.stop_file is None:
        parser.error("--job, --result and --stop-file are required")
    try:
        raw = args.job.read_bytes()
        run_job(json.loads(raw), args.result, args.stop_file, source_receipt=args.source_receipt,
                job_sha256=hashlib.sha256(raw).hexdigest())
        return 0
    except PilotError as error:
        emit("error", status=error.status, code=error.code, result_written=False)
        return error.exit_code
    except KeyboardInterrupt:
        emit("error", status="INTERRUPTED", code="KEYBOARD_INTERRUPT", result_written=False)
        return 130
    except MemoryError:
        # A Windows Job Object may deny committed memory before RSS increases;
        # ordinary completion-port memory notifications are not guaranteed.
        emit("error", status="RESOURCE_LIMIT", code="ALLOCATION_MEMORY_ERROR", result_written=False)
        return 137
    except Exception as error:
        emit("error", status="FAILED", code=type(error).__name__, detail=str(error)[:300],
             result_written=False)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
