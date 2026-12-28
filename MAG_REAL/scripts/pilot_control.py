"""Local UI controller for the owner-authorized performance calibration.

No scientific admission, network access, package installation or held-out
metrics. Plans use only fixed project workers and locally cached MovieLens.
The first submission is limited to two hours in total. Later submissions may
request up to twelve hours per part, with an explicit number of parts.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import uuid
import zipfile

from store import Rejected


SOURCE_SHA = {
    "ML1": "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20",
    "ML20": "96f243c338a8665f6bcc89c53edf6ee39162a846940de6b7c8c48aeada765ff3",
}
METHODS = ("MostPopular", "ItemKNN", "iALS", "EASE", "BPR-MF")
PREFIXES = (10_000, 100_000, 500_000, 1_000_000)
HARDWARE = "i7-8750H · 16 ГБ RAM · GTX 1060 6 ГБ · Windows 11 (со слов владельца)"
CLOSE_GRACE_SECONDS = 25
CLOSE_KILL_SECONDS = 5
JOB_STATES = {"PENDING", "COMPLETE", "FAILED", "TIMEOUT", "RESOURCE_LIMIT", "INTERRUPTED"}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def atomic(path, value):
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(encoded(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_windows_snapshot(path):
    """Allow the queue to replace a snapshot while this reader holds it open."""
    import ctypes
    from ctypes import wintypes
    import msvcrt

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                  ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
                                  wintypes.HANDLE]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    # GENERIC_READ; FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    # OPEN_EXISTING; FILE_ATTRIBUTE_NORMAL. This grants no write permission.
    handle = kernel.CreateFileW(str(path), 0x80000000, 0x1 | 0x2 | 0x4,
                                None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY | os.O_NOINHERIT)
    except BaseException:
        kernel.CloseHandle(handle)
        raise
    # The descriptor owns the handle after open_osfhandle succeeds.
    try:
        stream = os.fdopen(descriptor, "r", encoding="utf-8")
    except BaseException:
        os.close(descriptor)
        raise
    with stream:
        return stream.read()


def read_snapshot(path):
    if os.name == "nt":
        return _read_windows_snapshot(path)
    return path.read_text(encoding="utf-8")


def require(condition, message):
    if not condition:
        raise Rejected(message)


class Pilot:
    def __init__(self, root, state, *, executable=None):
        self.root = Path(root).resolve()
        self.state_directory = Path(state) / "pilot"
        self.state_directory.mkdir(parents=True, exist_ok=True)
        self.index = self.state_directory / "current.json"
        self.directory = self.root / "logs" / "study_pilot"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.executable = str(Path(executable or sys.executable).resolve())
        self.guard = threading.RLock()
        self.worker = None
        self.process = None
        self.halt = threading.Event()
        self.stop_file = None
        self.progress_file = None
        self.record = dict(state="IDLE", id="", error="", done=0, total=0,
                           parts_requested=1, parts_completed=0, hours_per_part=1.5,
                           batches=[], jobs=[], sources=[], created_utc=None)
        if self.index.is_file():
            try:
                envelope = json.loads(self.index.read_text(encoding="utf-8"))
                require(envelope["sha256"] == digest(envelope["body"]), "Повреждена запись калибровки.")
                record = envelope["body"]
                require(isinstance(record, dict), "Неверная запись калибровки.")
                require(isinstance(record.get("id"), str) and re.fullmatch(r"[a-f0-9]{32}", record["id"]),
                        "Повреждён идентификатор калибровки.")
                require(record.get("state") in {"RUNNING", "STOPPING", "INTERRUPTED", "STOPPED",
                                                "PART_COMPLETE", "ALL_COMPLETE", "ERROR"}, "Неверное состояние калибровки.")
                require(all(type(record.get(key)) is int and record[key] >= 0
                            for key in ("done", "total", "parts_requested", "parts_completed")),
                        "Повреждены счётчики калибровки.")
                require(record["done"] <= record["total"] and isinstance(record.get("batches"), list)
                        and all(isinstance(batch, dict) for batch in record["batches"]), "Неверная история калибровки.")
                require(isinstance(record.get("plan_sha256"), str) and
                        re.fullmatch(r"[a-f0-9]{64}", record["plan_sha256"]), "Нет привязки плана калибровки.")
                require(isinstance(record.get("jobs"), (list, dict)) and isinstance(record.get("error"), str),
                        "Неверные поля калибровки.")
                self.record = record
                if self.record["state"] in {"RUNNING", "STOPPING"}:
                    self.record.update(state="INTERRUPTED", error="Предыдущий процесс сайта завершился. Можно продолжить сохранённый план.")
                    self._save()
            except Exception:
                self.record.update(state="INVALID", error="Повреждена запись калибровки. Сохраните current.json для разбора; продолжение запрещено.")

    def _save(self):
        atomic(self.index, {"body": self.record, "sha256": digest(self.record)})

    def busy(self):
        return self.worker is not None and self.worker.is_alive()

    def sources(self):
        return [dict(profile=profile, name="MovieLens " + ("1M" if profile == "ML1" else "20M"),
                     status="LOCAL" if (self.root / "data/mag_verified_cache" / (profile + ".zip")).is_file() else "MISSING",
                     detail="Контроль SHA перед первым использованием в этом плане")
                for profile in SOURCE_SHA]

    def snapshot(self):
        with self.guard:
            result = copy.deepcopy(self.record)
            result.update(hardware={"declared": HARDWARE}, sources=self.sources(),
                          active="", elapsed_seconds=result.get("elapsed_seconds", 0), remaining_seconds=0,
                          report_ready=bool(result["id"]) and not self.busy(),
                          can_resume=bool(result["id"]) and not self.busy()
                          and result["state"] in {"PART_COMPLETE", "STOPPED", "INTERRUPTED", "ERROR"},
                          scientific_launch="BLOCKED", scope="CALIBRATION_ONLY")
            attempts = dict(result.get("job_details", {}))
            if self.progress_file and self.progress_file.is_file():
                try:
                    progress = json.loads(read_snapshot(self.progress_file))
                    states = progress.get("jobs")
                    require(progress.get("schema") == "MAG_PILOT_QUEUE_PART_1" and
                            progress.get("plan_sha256") == self.record.get("plan_sha256") and
                            isinstance(states, dict) and set(states) == set(self.record.get("job_ids", [])) and
                            all(value in JOB_STATES for value in states.values()) and
                            type(progress.get("total")) is int and progress["total"] == len(states) and
                            type(progress.get("done")) is int and
                            progress["done"] == sum(value == "COMPLETE" for value in states.values()),
                            "Некорректная запись текущего шага.")
                    for field in ("done", "total", "active", "elapsed_seconds", "remaining_seconds", "jobs"):
                        if field in progress:
                            result[field] = progress[field]
                    for attempt in progress.get("attempts", []):
                        attempts[attempt["job_id"]] = attempt
                except (OSError, ValueError, Rejected, TypeError, AttributeError):
                    pass
            if not self.busy():
                result.update(active="", remaining_seconds=0)
            if isinstance(result.get("jobs"), dict):
                rows = []
                for job_id in self.record.get("job_ids", list(result["jobs"])):
                    status = result["jobs"][job_id]
                    tokens = job_id.split("_", 2)
                    attempt = attempts.get(job_id, {})
                    detail = "Префикс до " + tokens[1] + " событий" if len(tokens) == 3 else ""
                    if attempt.get("reason"):
                        detail += " · " + str(attempt["reason"])
                    rows.append(dict(id=job_id, name=tokens[-1].replace("_", "-"),
                                     profile=tokens[0], status="RUNNING" if job_id == result["active"] else status,
                                     elapsed_seconds=attempt.get("elapsed_seconds"), detail=detail))
                result["jobs"] = rows
            result.pop("job_details", None)
            return result

    def _settings(self, request):
        hours, parts = request.get("hours"), request.get("parts")
        require(type(hours) in (int, float) and math.isfinite(hours) and 1 <= hours <= 12,
                "Укажите от 1 до 12 часов на часть.")
        require(type(parts) is int and 1 <= parts <= 12, "Укажите от 1 до 12 частей.")
        if not any(batch.get("done", 0) > 0 for batch in self.record.get("batches", [])):
            require(hours * parts <= 2, "Первый запуск: суммарно не более двух часов. По умолчанию одна часть на 1,5 часа.")
        return float(hours), parts

    def _plan(self, run_id):
        windows = json.loads((self.root / "MAG_REAL/science/windows.json").read_text(encoding="utf-8"))
        available = [profile for profile in SOURCE_SHA
                     if (self.root / "data/mag_verified_cache" / (profile + ".zip")).is_file()]
        require(available, "Нет локальных ML1.zip и ML20.zip в data/mag_verified_cache. Нужен прежний проверенный кэш студента.")
        source_files = ("scripts/pilot_workload.py", "MAG_REAL/scripts/ranking_core.py",
                        "MAG_REAL/scripts/boot.py", "MAG_REAL/science/windows.json", "checked/inputs.json")
        pins = []
        for relative in source_files:
            path = self.root / relative
            require(path.is_file() and not path.is_symlink(), "Отсутствует файл новой поставки: " + relative)
            pins.append(dict(path=relative, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        area = self.directory / run_id
        area.mkdir(exist_ok=False)
        (area / "jobs").mkdir()
        (area / "sources").mkdir()
        jobs = []
        for size in PREFIXES:
            for profile in available:
                for method in METHODS:
                    job_id = f"{profile}_{size}_{method.replace('-', '_')}"
                    body = dict(
                        schema="MAG_PILOT_JOB_1", job_id=job_id, profile=profile,
                        source_sha256=SOURCE_SHA[profile], method=method,
                        prefix_train_events=size, max_users=10_000, max_items=10_000,
                        positive_rating=4, selection="source_order_train_prefix_first_seen_caps",
                        cutoff_policy="calibration_windows_end_minus_60_days",
                        cutoff_timestamp=windows[profile]["end"] - 60 * 86400,
                        params=dict(seed=17, k=20, rank=32, alpha=10.0, reg=0.1, steps=3, lr=0.01),
                        requests=dict(count=1000, warmup=16, repeats=1, seed=17, top_k=10),
                        limits=dict(seconds=900, rss_bytes=8 * 2**30, model_bytes=6 * 2**30,
                                    reserve_bytes=512 * 2**20, threads=4, rss_poll_seconds=0.1),
                    )
                    job_path = area / "jobs" / (job_id + ".json")
                    atomic(job_path, body)
                    job_relative = job_path.relative_to(self.root).as_posix()
                    receipt_relative = (area / "sources" / (profile + ".json")).relative_to(self.root).as_posix()
                    jobs.append(dict(id=job_id, cwd=".", timeout_seconds=900,
                        argv=[self.executable, "-I", "-B", "-u", "scripts/pilot_workload.py",
                              "--job", job_relative, "--result", "{result_file}",
                              "--stop-file", "{stop_file}", "--source-receipt", receipt_relative],
                        inputs=[*pins, dict(path=job_relative, sha256=hashlib.sha256(job_path.read_bytes()).hexdigest())]))
        plan = dict(schema=1, purpose="CALIBRATION_ONLY", jobs=jobs)
        path = area / "plan.json"
        atomic(path, plan)
        return area, plan

    def command(self, request):
        with self.guard:
            require(isinstance(request, dict), "Неверная команда калибровки.")
            action = request.get("action")
            require(request.get("id") == self.record["id"], "Обновите страницу калибровки.")
            if action == "stop":
                require(set(request) == {"action", "id"}, "Неверные поля команды.")
                if self.busy():
                    self.halt.set()
                    if self.stop_file:
                        self.stop_file.touch(exist_ok=True)
                    self.record["state"] = "STOPPING"
                    self._save()
                return self.snapshot()
            require(action in {"start", "resume"} and set(request) == {"action", "id", "hours", "parts"},
                    "Неверные поля команды калибровки.")
            require(not self.busy(), "Дождитесь остановки текущей части.")
            require(self.record["state"] != "INVALID", self.record["error"])
            hours, parts = self._settings(request)
            if action == "start":
                require(not self.record["id"] or self.record["state"] == "ALL_COMPLETE",
                        "Продолжите сохранённый план. Завершённые задания будут пропущены.")
                run_id = uuid.uuid4().hex
                area, plan = self._plan(run_id)
                history = self.record.get("batches", [])
                self.record = dict(state="RUNNING", id=run_id, error="", done=0,
                    total=len(plan["jobs"]), parts_requested=parts, parts_completed=0,
                    hours_per_part=hours, batches=history,
                    jobs={job["id"]: "PENDING" for job in plan["jobs"]},
                    job_ids=[job["id"] for job in plan["jobs"]], sources=[],
                    created_utc=now(), plan_sha256=digest(plan),
                    purpose="CALIBRATION_ONLY", scientific_admission_changed=False)
            else:
                require(self.snapshot()["can_resume"], "Этот план не ожидает продолжения.")
                area = self.directory / self.record["id"]
                plan = json.loads((area / "plan.json").read_text(encoding="utf-8"))
                require(digest(plan) == self.record["plan_sha256"], "План изменён. Продолжение запрещено.")
                self.record.update(state="RUNNING", error="", parts_requested=parts,
                                   parts_completed=0, hours_per_part=hours)
            self.halt.clear()
            self.stop_file = self.progress_file = None
            self._save()
            self.worker = threading.Thread(target=self._run, args=(area, hours, parts),
                                           name="MAG-calibration", daemon=True)
            self.worker.start()
            return self.snapshot()

    def _run(self, area, hours, parts):
        batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
        batch = dict(id=batch_id, start_utc=now(), requested_parts=parts,
                     hours_per_part=hours, parts=[], done=self.record["done"])
        try:
            for index in range(parts):
                if self.halt.is_set():
                    break
                prefix = area / (batch_id + f"_part{index + 1:02d}")
                summary = prefix.with_suffix(".json")
                progress = prefix.with_suffix(".progress.json")
                stop = prefix.with_suffix(".stop")
                log_path = prefix.with_suffix(".log")
                self.stop_file, self.progress_file = stop, progress
                with self.guard:
                    self.record["active_part"] = index + 1
                argv = [self.executable, "-I", "-X", "utf8", "-B", "-u", "scripts/pilot_queue.py",
                        "--plan", str((area / "plan.json").relative_to(self.root)),
                        "--state", str((area / "queue").relative_to(self.root)),
                        "--budget-seconds", str(int(hours * 3600)), "--grace-seconds", "15",
                        "--memory-limit-mib", "8192", "--stop-file", str(stop.relative_to(self.root)),
                        "--summary", str(summary.relative_to(self.root)),
                        "--progress", str(progress.relative_to(self.root)), "--watch-stdin"]
                with log_path.open("x", encoding="utf-8", newline="\n") as log:
                    def write(text):
                        log.write(text)
                        log.flush()
                        sys.stdout.write(text)
                        sys.stdout.flush()
                    write("PURPOSE: bounded performance calibration; no scientific metrics\nSTART_UTC: " + now() + "\n")
                    with self.guard:
                        if self.halt.is_set():
                            write("FINISH_UTC: " + now() + "\nSTATUS: STOPPED EXIT: 130\n")
                            break
                        self.process = subprocess.Popen(argv, cwd=self.root, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", bufsize=1)
                        if self.halt.is_set():
                            stop.touch(exist_ok=True)
                    for line in self.process.stdout:
                        write(line)
                    code = self.process.wait()
                    self.process.stdout.close()
                    if self.process.stdin:
                        self.process.stdin.close()
                    self.process = None
                    write("QUEUE_FINISH_UTC: " + now() + f"\nQUEUE_EXIT: {code}\n")
                require(summary.is_file(), "Очередь не сохранила итог части. Скачайте журнал.")
                result = json.loads(summary.read_text(encoding="utf-8"))
                require(isinstance(result, dict) and result.get("schema") == "MAG_PILOT_QUEUE_PART_1"
                        and type(result.get("exit")) is int and result["exit"] == code,
                        "Некорректный итог очереди. Скачайте журнал.")
                require(result.get("status") in ({0: {"ALL_COMPLETE", "PART_COMPLETE"},
                          1: {"FAILED"}, 2: {"BLOCKED"}, 130: {"INTERRUPTED"}}.get(code, set())),
                        "Статус очереди не совпадает с кодом завершения.")
                if code in (0, 130):
                    expected = json.loads((area / "plan.json").read_text(encoding="utf-8"))
                    require(result.get("plan_sha256") == self.record["plan_sha256"] == digest(expected),
                            "Итог относится к другому плану.")
                    states = result.get("jobs")
                    require(isinstance(states, dict) and set(states) == {job["id"] for job in expected["jobs"]},
                            "Неполный список заданий в итоге очереди.")
                    require(all(value in JOB_STATES for value in states.values()),
                            "Неизвестный статус задания в итоге очереди.")
                    require(type(result.get("done")) is int and type(result.get("total")) is int
                            and result["total"] == len(states)
                            and result["done"] == sum(value == "COMPLETE" for value in states.values()),
                            "Некорректные счётчики очереди.")
                    require(result["status"] != "ALL_COMPLETE" or result["done"] == result["total"],
                            "Не все задания завершены.")
                    require(code != 0 or "FAILED" not in states.values(), "Очередь содержит ошибочное задание.")
                    require(result["status"] != "PART_COMPLETE" or result["done"] < result["total"],
                            "Завершённый план ошибочно отмечен как незавершённый.")
                batch["parts"].append(dict(number=index + 1, exit=code, summary=summary.name,
                                           status=result.get("status"), done=result.get("done", self.record["done"])))
                with self.guard:
                    if code == 0:
                        self.record["parts_completed"] = index + 1
                    if code in (0, 130):
                        for key in ("done", "total", "jobs", "elapsed_seconds"):
                            if key in result:
                                self.record[key] = result[key]
                        details = self.record.setdefault("job_details", {})
                        for attempt in result.get("attempts", []):
                            details[attempt["job_id"]] = attempt
                    self._save()
                batch["done"] = self.record["done"]
                if result.get("status") == "ALL_COMPLETE":
                    with self.guard:
                        self.record["state"] = "ALL_COMPLETE"
                    break
                if code == 130:
                    self.halt.set()
                if self.halt.is_set():
                    break
                require(code == 0, "Очередь завершилась с ошибкой. Скачайте ZIP для разбора.")
            with self.guard:
                if self.record["state"] != "ALL_COMPLETE":
                    self.record["state"] = "STOPPED" if self.halt.is_set() else "PART_COMPLETE"
        except Exception as error:
            with self.guard:
                self.record.update(state="ERROR", error=str(error))
        finally:
            if self.process is not None and self.process.poll() is None:
                if self.stop_file:
                    self.stop_file.touch(exist_ok=True)
                if self.process.stdin:
                    self.process.stdin.close()
                try:
                    self.process.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    self.process.terminate()
                    self.process.wait(timeout=10)
                self.process = None
            with self.guard:
                batch.update(finish_utc=now(), status=self.record["state"], error=self.record.get("error", ""))
                self.record["batches"].append(batch)
                self._save()
                atomic(area / (batch_id + "_batch.json"), batch)
                status = self.record["state"]
                code = 0 if status in {"ALL_COMPLETE", "PART_COMPLETE"} else 130 if status == "STOPPED" else 1
                receipt = ("PURPOSE: controller acceptance of calibration receipts\nSTART_UTC: " + batch["start_utc"] +
                           "\nFINISH_UTC: " + batch["finish_utc"] + "\nERROR: " + batch["error"] +
                           f"\nSTATUS: {status} EXIT: {code}\n")
                with (area / (batch_id + "_controller.log")).open("x", encoding="utf-8") as log:
                    log.write(receipt)
                sys.stdout.write(receipt)
                sys.stdout.flush()

    def export(self, run_id):
        with self.guard:
            require(not self.busy(), "Остановите расчёт перед выгрузкой полного журнала.")
            require(run_id == self.record["id"] and re.fullmatch(r"[a-f0-9]{32}", run_id or ""),
                    "Выберите калибровочный план.")
            area = self.directory / run_id
            output = io.BytesIO()
            with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                total = 0
                files = {}
                for path in sorted(area.rglob("*")):
                    if not path.is_file() or path.suffix not in {".json", ".log", ".sqlite3", ".sqlite", ".db"}:
                        continue
                    require(not path.is_symlink() and path.resolve().is_relative_to(area.resolve()), "Неверный путь результата.")
                    total += path.stat().st_size
                    require(total <= 128 * 2**20, "Журналы больше 128 МиБ. Сохраните папку плана для разбора.")
                    data = path.read_bytes()
                    name = path.relative_to(area).as_posix()
                    archive.writestr(name, data)
                    files[name] = hashlib.sha256(data).hexdigest()
                state_data = encoded(self.snapshot())
                archive.writestr("ui_state.json", state_data)
                files["ui_state.json"] = hashlib.sha256(state_data).hexdigest()
                archive.writestr("archive_manifest.json", encoded(dict(
                    created_utc=now(), purpose="CALIBRATION_ONLY", files=files,
                    scope="CPU training and request timing; no scientific admission or held-out quality")))
            return output.getvalue()

    def close(self):
        self.halt.set()
        if self.stop_file:
            self.stop_file.touch(exist_ok=True)
        process = self.process
        if process and process.stdin:
            try:
                process.stdin.close()
            except OSError:
                pass
        if self.worker and self.worker.is_alive():
            self.worker.join(timeout=CLOSE_GRACE_SECONDS)
        if self.worker and self.worker.is_alive():
            process = self.process
            if process and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=CLOSE_KILL_SECONDS)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=CLOSE_KILL_SECONDS)
            self.worker.join(timeout=CLOSE_KILL_SECONDS)
        if self.worker and self.worker.is_alive():
            raise RuntimeError("CALIBRATION_STOP_INCOMPLETE")
