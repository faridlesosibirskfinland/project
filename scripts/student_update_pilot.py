#!/usr/bin/env python3
r"""Update the student's existing Windows clone, preserve its pilot, then open MAG.

Standalone copy: STUDENT_UPDATE_PILOT_e210e36.py in the existing project root.
Run with runtime\python.exe -I -X utf8 -B -u STUDENT_UPDATE_PILOT_e210e36.py.
This utility never resets a queue, changes a scientific recipe, or pushes Git.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
from urllib.parse import urlsplit
import uuid

FIX_TARGET = "e210e3635c06828ebcb5e693ca56a4fba5307dc2"
RUN_ID = "ae2c9d06ced84851a9ff6e7bc8e1645e"
PLAN_SHA = "e86cb86f27ab3994618e33d48f1ebcff3ec25300488403e5149b940a2fbc25fb"
PINS = {
    "scripts/pilot_queue.py": "02767ec90c4bda24385d7faffd1ef0055e497188e83fb91d63e499e67b9935cb",
    "MAG_REAL/scripts/pilot_control.py": "ed481ba51e6579744f0697aa5635861fda9820103c1b82d80841b2c1e79a5aba",
    "scripts/pilot_queue_compat.json": "9aae03985cbcc3338fd358180475fcb67aeab9ef39803adeff272363c8bd4303",
    "scripts/pilot_workload.py": "8b2c5dd5239e6935799b11286a5cb1da604af5b0a7fe93cb8b215106662e45c4",
    "MAG_REAL/scripts/ranking_core.py": "03b85143d668df4de5529bd060d48dda4e917a22cfc2ed1314f7b27074f080ec",
    "MAG_REAL/scripts/boot.py": "026100a3fec2506d7b7fcc66a1af0ce52456802957513a99675f61f57c6ec417",
    "MAG_REAL/science/windows.json": "ea67f6b2de0eecbe78395cb973e56533d1826b36f30cced243d6add1acc1959b",
    "checked/inputs.json": "41a09fa5a83f3debf197d8bdeb55da3c73e67a8ed987d113a0885f010af3dbd2",
    "START_MAG.cmd": "99eeeb6030b9301daf2c57c0c19640782d97ba638047895a4d88fbfd662e995c",
}
COMPLETED = {
    "ML1_10000_MostPopular": "b9f0149ed5d8df0d12dcbb1fe65bb03c550dcf4fd1ca2761cfbb535dd87cd6ec",
    "ML1_10000_ItemKNN": "bf59cea9d6ca0cacc82fd111e563afc07e336d8ccdd94c99f309fbd15209de9f",
    "ML1_10000_iALS": "b23740a8e92cb301be953f926081e6ce0966b792413c8b37021f05395f61251b",
}


class Blocked(RuntimeError):
    pass


def need(condition, reason):
    if not condition:
        raise Blocked(reason)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def file_sha(path):
    need(path.is_file() and not path.is_symlink(), "MISSING_OR_UNSAFE_FILE: " + path.name)
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Git:
    def __init__(self, root, emit):
        self.root, self.emit = root, emit

    def call(self, *args, allowed=(0,), visible=False):
        self.emit("COMMAND: git " + " ".join(args))
        env = os.environ.copy()
        env.update(GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="Never")
        for key in list(env):
            if key.startswith("GIT_TRACE"):
                del env[key]
        private_output = args[:2] == ("remote", "get-url")
        try:
            result = subprocess.run(["git", *args], cwd=self.root, env=env,
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                encoding="utf-8", errors="replace", timeout=60)
        except subprocess.TimeoutExpired as error:
            if not private_output and error.output:
                data = error.output.decode("utf-8", errors="replace") if isinstance(error.output, bytes) else error.output
                self.emit(data.rstrip())
            raise
        if not private_output and (visible or result.returncode not in allowed):
            self.emit(result.stdout.rstrip())
        need(result.returncode in allowed,
             "GIT_COMMAND_FAILED: " + args[0] + " EXIT " + str(result.returncode))
        return result.stdout.strip(), result.returncode


def validate_origin(url):
    if url in {"git@github.com:faridlesosibirskfinland/project.git",
               "git@github.com:faridlesosibirskfinland/project"}:
        return
    parsed = urlsplit(url)
    need(parsed.scheme in {"https", "ssh"} and parsed.hostname == "github.com"
         and parsed.path.rstrip("/") in {"/faridlesosibirskfinland/project",
                                         "/faridlesosibirskfinland/project.git"}
         and not parsed.password and not parsed.query and not parsed.fragment
         and parsed.port in (None, 22 if parsed.scheme == "ssh" else 443)
         and parsed.username == ("git" if parsed.scheme == "ssh" else None), "WRONG_GIT_ORIGIN")


def running_mag(root):
    # Return only process IDs from this exact project, never unrelated commands.
    command = r"""$ErrorActionPreference='Stop';
$root=[IO.Path]::GetFullPath($env:MAG_STUDENT_ROOT).TrimEnd('\')+'\';
$items=@(Get-CimInstance Win32_Process -ErrorAction Stop |
  Where-Object { $_.ProcessId -ne [int]$env:MAG_STUDENT_HELPER_PID });
$unknown=@($items | Where-Object { $_.ExecutablePath -and
  $_.ExecutablePath.StartsWith($root,[StringComparison]::OrdinalIgnoreCase) -and -not $_.CommandLine }).Count;
$ids=@($items | Where-Object {
  $c=$_.CommandLine; $e=$_.ExecutablePath;
  $owned=($e -and $e.StartsWith($root,[StringComparison]::OrdinalIgnoreCase)) -or
         ($c -and $c.IndexOf($root,[StringComparison]::OrdinalIgnoreCase) -ge 0);
  $owned -and $c -and $c -match '(?i)(webapp|pilot_queue|pilot_workload|boot)\.py(?:[\s"]|$)'
} | Select-Object -ExpandProperty ProcessId);
ConvertTo-Json -InputObject @{active=$ids; unknown_owned=$unknown} -Compress"""
    env = os.environ.copy()
    env["MAG_STUDENT_ROOT"] = str(root)
    env["MAG_STUDENT_HELPER_PID"] = str(os.getpid())
    result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
        env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        encoding="utf-8", errors="replace", timeout=20)
    need(result.returncode == 0, "MAG_PROCESS_CHECK_FAILED: cannot establish that the old server is closed")
    report = json.loads(result.stdout.lstrip("\ufeff"))
    need(type(report) is dict and type(report.get("unknown_owned")) is int,
         "MAG_PROCESS_CHECK_INVALID")
    need(report["unknown_owned"] == 0, "MAG_PROCESS_OWNERSHIP_UNCERTAIN: an application in this project has no readable command line")
    ids = report.get("active")
    need(type(ids) is list and all(type(pid) is int and pid > 0 for pid in ids), "MAG_PROCESS_CHECK_INVALID")
    return ids


def require_closed(root):
    need(not running_mag(root), "MAG_STILL_RUNNING: close the previous MAG server window and run this file again")


def saved_state(root):
    area = root / "logs/study_pilot" / RUN_ID
    need(area.is_dir() and not area.is_symlink() and area.resolve().is_relative_to(root),
         "SAVED_PILOT_MISSING: use the existing project containing this plan")
    index = root / "MAG_Handoff/state/pilot/current.json"
    files = [p for p in area.rglob("*") if p.is_file() or p.is_symlink()] + [index]
    need(all(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root) for p in files),
         "SAVED_STATE_MISSING_OR_UNSAFE_PATH")
    need(len(files) <= 4096 and sum(p.stat().st_size for p in files) <= 64 * 2**20, "PILOT_STATE_EXCEEDS_BOUNDED_CHECK")
    snapshot = {p.relative_to(root).as_posix(): file_sha(p) for p in files}
    plan = json.loads((area / "plan.json").read_text(encoding="utf-8"))
    need(digest(plan) == PLAN_SHA, "SAVED_PLAN_CHANGED")
    inputs = {}
    for job in plan["jobs"]:
        for pin in job["inputs"]:
            path = Path(pin["path"])
            path = (root / path).resolve() if not path.is_absolute() else path.resolve()
            need(path.is_relative_to(root), "PLAN_INPUT_OUTSIDE_PROJECT")
            if path not in inputs:
                inputs[path] = file_sha(path)
            need(inputs[path] == pin["sha256"], "PLAN_INPUT_CHANGED: " + path.relative_to(root).as_posix())
    envelope = json.loads(index.read_text(encoding="utf-8"))
    body = envelope["body"]
    need(envelope["sha256"] == digest(body) and body["id"] == RUN_ID
         and body["plan_sha256"] == PLAN_SHA
         and body.get("state") in {"ERROR", "INTERRUPTED", "STOPPED", "PART_COMPLETE", "ALL_COMPLETE", "RUNNING", "STOPPING"},
         "SAVED_UI_STATE_CHANGED_OR_DIFFERENT_PLAN")
    db_path = area / "queue/queue.sqlite"
    need(db_path.is_file() and not db_path.is_symlink() and db_path.resolve().is_relative_to(root),
         "SAVED_QUEUE_MISSING_OR_UNSAFE_PATH")
    db = sqlite3.connect(":memory:")
    try:
        db.deserialize(db_path.read_bytes())
        db.execute("pragma query_only=ON")
        need(db.execute("pragma quick_check").fetchall() == [("ok",)], "SAVED_QUEUE_CORRUPT")
        records = {}
        for name, payload, sha in db.execute("select name,payload,sha256 from receipts"):
            value = json.loads(payload)
            need(digest(value) == sha, "SAVED_RECEIPT_CORRUPT")
            records[name] = value
    finally:
        db.close()
    binding = records["plan"]
    need(digest(binding["plan"]) == PLAN_SHA and Path(binding["root"]).resolve() == root,
         "SAVED_PLAN_ROOT_OR_BINDING_CHANGED")
    complete = {}
    for name, value in records.items():
        if name.startswith("attempt_finish:") and value.get("status") == "COMPLETE":
            result_path = Path(value["result_file"]).resolve()
            need(result_path.is_relative_to(area.resolve()), "SAVED_RESULT_OUTSIDE_PLAN")
            sha = file_sha(result_path)
            need(sha == value["result_sha256"], "SAVED_RESULT_CHANGED")
            result = json.loads(result_path.read_text(encoding="utf-8"))
            need(result.get("job_id") == value["job_id"] and result.get("status") == "COMPLETE",
                 "SAVED_RESULT_BINDING_CHANGED")
            complete[value["job_id"]] = sha
    need(all(complete.get(job) == sha for job, sha in COMPLETED.items()), "THREE_CONFIRMED_RESULTS_NOT_FOUND")
    return snapshot, len(complete)


def verify_installed(root):
    for relative, expected in PINS.items():
        need(file_sha(root / relative) == expected, "INSTALLED_VERSION_MISMATCH: " + relative)
    compatibility = json.loads((root / "scripts/pilot_queue_compat.json").read_text(encoding="utf-8"))
    need(compatibility["to"] == PINS["scripts/pilot_queue.py"], "QUEUE_COMPATIBILITY_MISMATCH")


def launch_mag(root):
    subprocess.Popen([os.environ.get("COMSPEC", "cmd.exe"), "/d", "/c", "START_MAG.cmd"],
        cwd=root, creationflags=subprocess.CREATE_NEW_CONSOLE)


def require_clean(git):
    for args in (("diff", "--quiet", "--"), ("diff", "--cached", "--quiet", "--")):
        _, code = git.call(*args, allowed=(0, 1))
        if code:
            git.call("status", "--short", "--untracked-files=no", visible=True)
        need(code == 0, "TRACKED_CHANGES_PRESENT: preserve local changes and send this log")


def update_and_open(root, emit, receipt):
    need((root / ".git").exists(), "MISSING_GIT_CHECKOUT: this working folder is not a Git clone; send this log")
    git = Git(root, emit)
    top, _ = git.call("rev-parse", "--show-toplevel")
    need(Path(top).resolve() == root, "WRONG_PROJECT_ROOT")
    branch, _ = git.call("symbolic-ref", "--quiet", "--short", "HEAD")
    need(branch == "main", "EXPECTED_MAIN_BRANCH")
    origins, _ = git.call("remote", "get-url", "--all", "origin")
    need(len(origins.splitlines()) == 1, "EXPECTED_ONE_FETCH_ORIGIN")
    validate_origin(origins)
    for name in ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "rebase-merge", "rebase-apply", "BISECT_LOG"):
        value, _ = git.call("rev-parse", "--git-path", name)
        path = Path(value)
        need(not (path if path.is_absolute() else root / path).exists(), "UNFINISHED_GIT_OPERATION: " + name)
    require_clean(git)
    require_closed(root)
    before, completed = saved_state(root)
    receipt.update(complete_before=completed, state_files=len(before), state_sha256=digest(before))
    receipt["local_head_before"], _ = git.call("rev-parse", "HEAD")
    git.call("fetch", "--no-tags", "origin", "refs/heads/main", visible=True)
    remote, _ = git.call("rev-parse", "FETCH_HEAD^{commit}")
    need(re.fullmatch(r"[0-9a-f]{40}", remote), "INVALID_REMOTE_HEAD")
    git.call("merge-base", "--is-ancestor", FIX_TARGET, remote)
    git.call("merge-base", "--is-ancestor", receipt["local_head_before"], remote)
    require_closed(root)
    need(saved_state(root)[0] == before, "SAVED_STATE_CHANGED_DURING_UPDATE")
    require_clean(git)
    git.call("merge", "--ff-only", "--no-edit", remote, visible=True)
    head, _ = git.call("rev-parse", "HEAD")
    need(head == remote, "LOCAL_HEAD_DIFFERS_FROM_FETCHED_MAIN")
    require_clean(git)
    verify_installed(root)
    after, completed_after = saved_state(root)
    need(after == before and completed_after == completed, "SAVED_STATE_NOT_PRESERVED")
    live, _ = git.call("ls-remote", "--exit-code", "origin", "refs/heads/main")
    need(live.split() == [head, "refs/heads/main"], "REMOTE_MAIN_CHANGED_DURING_UPDATE: run again")
    require_closed(root)
    receipt.update(local_head=head, verified_remote_main=head, preserved_complete=completed,
                   preserved_state_files=len(after), verified_pins=len(PINS), plan_sha256=PLAN_SHA)
    emit("VERIFIED_REMOTE_MAIN: " + head)
    emit("PRESERVED_COMPLETE: " + str(completed))
    emit("VERIFIED_QUEUE_SHA256: " + PINS["scripts/pilot_queue.py"])
    launch_mag(root)
    receipt["start_mag_launch_requested"] = True
    emit("START_MAG_LAUNCH_REQUESTED: select 1.5 hours, 1 part, Continue in the existing plan")


def main():
    source = Path(__file__).resolve()
    root = source.parent.parent if source.parent.name == "scripts" else source.parent
    logs = root / "logs"
    need(not logs.is_symlink(), "UNSAFE_LOG_DIRECTORY")
    logs.mkdir(exist_ok=True)
    stem = "student_update_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    log_path, receipt_path = logs / (stem + ".log"), logs / (stem + ".json")
    receipt = dict(purpose="Update the exact Windows pilot clone and preserve completed results",
        start_utc=now(), fix_target=FIX_TARGET, status="BLOCKED", exit=2,
        native_fix_acceptance="PENDING", network_writes="none")
    with log_path.open("x", encoding="utf-8", newline="\n") as log:
        def emit(text):
            log.write(str(text) + "\n")
            log.flush()
            try:
                print(text, flush=True)
            except UnicodeEncodeError:
                print(str(text).encode("ascii", errors="backslashreplace").decode("ascii"), flush=True)
        emit("PURPOSE: " + receipt["purpose"])
        emit("START_UTC: " + receipt["start_utc"])
        emit("PROJECT_ROOT: " + str(root))
        try:
            need(os.name == "nt" and sys.version_info >= (3, 11), "WINDOWS_PYTHON_3_11_OR_NEWER_REQUIRED")
            update_and_open(root, emit, receipt)
            receipt.update(status="PASS_UPDATE_READY", exit=0)
        except Exception as error:
            receipt["error"] = type(error).__name__ + ": " + str(error)
            emit("ERROR: " + receipt["error"])
        finally:
            receipt["finish_utc"] = now()
            with receipt_path.open("x", encoding="utf-8", newline="\n") as output:
                json.dump(receipt, output, ensure_ascii=False, indent=2)
                output.write("\n")
            emit("FINISH_UTC: " + receipt["finish_utc"])
            emit("STATUS: " + receipt["status"] + " EXIT: " + str(receipt["exit"]))
            emit("SEND_LOG: " + log_path.relative_to(root).as_posix())
            emit("RECEIPT: " + receipt_path.relative_to(root).as_posix())
    return receipt["exit"]


if __name__ == "__main__":
    raise SystemExit(main())
