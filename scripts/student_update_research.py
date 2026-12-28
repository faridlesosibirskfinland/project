#!/usr/bin/env python3
r"""Update the student's Windows clone and open the full-study site.

Standalone copy: STUDENT_UPDATE_RESEARCH.py in the existing project root.
Run with runtime\python.exe -I -X utf8 -B -u STUDENT_UPDATE_RESEARCH.py.
This utility never resets a queue, changes a scientific recipe, or pushes Git.
The release is identified by its exact installed hashes and fetched origin/main;
e210e36 is only the minimum required ancestor, not the new release identifier.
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

MINIMUM_BASE = "e210e3635c06828ebcb5e693ca56a4fba5307dc2"
RUN_ID = "ae2c9d06ced84851a9ff6e7bc8e1645e"
PLAN_SHA = "e86cb86f27ab3994618e33d48f1ebcff3ec25300488403e5149b940a2fbc25fb"
CORE_PATH = "MAG_REAL/scripts/ranking_core.py"
PREVIOUS_CORE_SHA = "03b85143d668df4de5529bd060d48dda4e917a22cfc2ed1314f7b27074f080ec"
PREVIOUS_QUEUE_SHA = "02767ec90c4bda24385d7faffd1ef0055e497188e83fb91d63e499e67b9935cb"
PINS = {
    'scripts/pilot_queue.py': '416510a766d95ed6d02edd81e0907d68418556815a233ffb81a684645bd84ca5',
    'MAG_REAL/scripts/pilot_control.py': 'ed481ba51e6579744f0697aa5635861fda9820103c1b82d80841b2c1e79a5aba',
    'scripts/pilot_queue_compat.json': '9aae03985cbcc3338fd358180475fcb67aeab9ef39803adeff272363c8bd4303',
    'scripts/pilot_code_compat.json': 'aef8d21d079af004722250aeff42ef45a202b902ce55fd6661ef7d901cfd7f3d',
    'scripts/pilot_workload.py': '8b2c5dd5239e6935799b11286a5cb1da604af5b0a7fe93cb8b215106662e45c4',
    'MAG_REAL/scripts/ranking_core.py': 'fb38d8fa00483d1017fd47ac5667db468c78feb07c5bf89ed0e9aae87a8f597e',
    'MAG_REAL/scripts/boot.py': '026100a3fec2506d7b7fcc66a1af0ce52456802957513a99675f61f57c6ec417',
    'MAG_REAL/science/windows.json': 'ea67f6b2de0eecbe78395cb973e56533d1826b36f30cced243d6add1acc1959b',
    'checked/inputs.json': '41a09fa5a83f3debf197d8bdeb55da3c73e67a8ed987d113a0885f010af3dbd2',
    'START_MAG.cmd': '99eeeb6030b9301daf2c57c0c19640782d97ba638047895a4d88fbfd662e995c',
    'MAG_REAL/scripts/full_study_executor.py': 'a92c12db74e7befe977160d3797dd2d0a409bd178ae9f91ef246349f54229789',
    'MAG_REAL/scripts/full_study_release.py': '6da864575b03134d45221f1fa8aa612d583c781e91a46b39f0cd520f2e42c2ce',
    'MAG_REAL/scripts/full_study_approval.py': 'a76884e36a04f9ca0faaa2c589a5a3a84ef7e339313562aa819c9bf689a38a1b',
    'MAG_REAL/scripts/executor_core.py': '2865e49affb3a5e29678898ab0fcf0dbc94e8b34728ba1cec82fe84ec8faf86f',
    'MAG_REAL/scripts/r01_native_adapters.py': 'dc33a19eab6bc6e640292ecb610eec47bb77ef1b9534618f4af046fa4c312b23',
    'MAG_REAL/scripts/r01_block.py': '511a64d18041c25b1cdfd6302f4429757b0408f0c2fc4f7c8ff4b0983e78ade5',
    'MAG_REAL/scripts/thesis.py': '4c50cc5c46243e56a2d08f90934366a6328111897f29a5b0d475c06c384982ed',
    'MAG_REAL/scripts/webapp.py': 'b2bc9b2ed27b59f84f02ad6726017507bca36fae89130646d8a0860a9416fb56',
    'MAG_REAL/web/thesis.html': '32a75adb422c6d081ecb99146a1c7bd8da0d860f75377abcad5e158c9bede19e',
    'MAG_REAL/web/thesis.js': '2880793371a95f8c29f96f140510df8e108a8c23c0f2e4cad321b4ae13279486',
    'MAG_REAL/scripts/extension.json': '0970b953b0f3aebe52eafa55db063cdad76e566503c4a3c37656f1e873196a76',
    'MAG_REAL/science/stage.json': 'fab0ebafcb86b3708640f3d6f68aa7fd2d8bfe53e06551aaa7d8c1330571d85a',
}
COMPLETED = {
    "ML1_1000000_BPR_MF": "c03d9b316dc8f0e3a95e0aa7847e30f3e8ae97d375ab2748dde32a44b8e27de0",
    "ML1_1000000_EASE": "56c655d497080d130db302537442590a512f9c94734c5294f6545320a5d9078e",
    "ML1_1000000_ItemKNN": "1ebbe154a8eb5ae4763f52b64ce3a8ec8ffa8793addd8d5bda7f7146cda48314",
    "ML1_1000000_MostPopular": "be2ded4edaee5a139f91ff571e61a158804a03aa82031d887d995f6df3e9717e",
    "ML1_1000000_iALS": "215c94fd92297583fa68772e79509f1638bda967eebc526a4807c856be86dae9",
    "ML1_100000_BPR_MF": "29ee84ca76c31eba154ffd5ac50f370c66d24dc20140d2c61833a0f9ad8c99a0",
    "ML1_100000_EASE": "c80ae460c2f84caa0d168046bdc1ce9747be7b7e89d49c7ad7796ffa81c5d819",
    "ML1_100000_ItemKNN": "005543424a3770fbd3894deb53f7edc2f9c15598ca83193df344d37eaa69170f",
    "ML1_100000_MostPopular": "1111384880619cdaa9cd64e2b095db1c39af59d75d3880159021bb3dd5f89812",
    "ML1_100000_iALS": "4d21d307dcd111996f11b004db5a1cf474e8b3a546b688f94774ed1a383ebe14",
    "ML1_10000_BPR_MF": "801b5eca12500b0c11f014a4f496ec0a7e2e55b04fd8e5151314c66de1b1413b",
    "ML1_10000_EASE": "c8299522593d551edd0b97638b61c15a4626a0c81ac12f62e1b0daaca738243d",
    "ML1_10000_ItemKNN": "bf59cea9d6ca0cacc82fd111e563afc07e336d8ccdd94c99f309fbd15209de9f",
    "ML1_10000_MostPopular": "b9f0149ed5d8df0d12dcbb1fe65bb03c550dcf4fd1ca2761cfbb535dd87cd6ec",
    "ML1_10000_iALS": "b23740a8e92cb301be953f926081e6ce0966b792413c8b37021f05395f61251b",
    "ML1_500000_BPR_MF": "d35ac47fc8f7da08c81d5c12436b1d05bab4078730ae711401b6b7565ab9d61c",
    "ML1_500000_EASE": "47b7c919cc13c9244ca5f3feb09df4c853a295f6fc02d89d2b74e611e963c1d1",
    "ML1_500000_ItemKNN": "59c5abb26c4cbf20307160a34e1a1f3b94796ccc8631653d3ee4c72770c6d650",
    "ML1_500000_MostPopular": "8fb0b4dfa3e3b47fe92f7ad20d2894d417b3d2e929925cf1e3cb7710ff4e015a",
    "ML1_500000_iALS": "88433cdd3fb86aa6c32360b5e830506f5ebe46202788e3c99de89fd975a8508e",
    "ML20_1000000_BPR_MF": "fde98eb173272dd79863bbe4c41c12325382f56d46873f6c8135abb10e4869aa",
    "ML20_1000000_ItemKNN": "51ddb4ada81cbf815050cbc0ca3ebc7ae8fbd4328f7f8ebe834b4e162491ec81",
    "ML20_1000000_MostPopular": "ff3b74e69c471f3effb3c33706269044e7ec91dc1043bf7588f5bbc7aef4076e",
    "ML20_1000000_iALS": "1a09e6950d70f193b6383dbad72c625e0ff578de3b48606f09b54adf5383dcb7",
    "ML20_100000_BPR_MF": "01d4356d77282c8530074ea7ecab00725e7ec823a704a363c5802e0320329409",
    "ML20_100000_ItemKNN": "1b1d8bb407f1209cc28d46ecbbb0257d67d87662d9a2aeb9eabd3673352f9bd0",
    "ML20_100000_MostPopular": "54665afd3a6a20f94cf39e7a6b31c14984fb25a1986691e5220e2c68d9464f98",
    "ML20_100000_iALS": "bd4097c88e31e9cbacc3e83c8507e3f9a4f951c6c9d3777a8252936d8d13a5c8",
    "ML20_10000_BPR_MF": "6e4b02bd1b686de6f9f36c680c1af76d6fbcdaaf04755e000bd0604b093c8429",
    "ML20_10000_EASE": "23cbbc6c7f1394810c0b3b72831d36424d8e01a063c1f6f174ad7a0426f2a966",
    "ML20_10000_ItemKNN": "0b187eddc14aa3cde26453b41005a4ae9fce5bb5d3d6fa91655160651e140634",
    "ML20_10000_MostPopular": "cab4a6e9c647f00a270173c5b17f81663baf2040e80497ba5e0a08c10ee9428c",
    "ML20_10000_iALS": "a8d29716ab5684a0cf88dcf3ae4f8a0f16a5a7fffbad3716c745332795944f9a",
    "ML20_500000_BPR_MF": "3264bf0f6207836302dbc026bbd09f71c3ef66f27154e95046a45e9efcc6d12a",
    "ML20_500000_ItemKNN": "fe738081cc700ebf571b3f22edf1ec46669bd3c7edc0e8d751f33c5d0ea3e286",
    "ML20_500000_MostPopular": "2395eb33beff73be9b415ae94dc7c26002a111058bd4e4abb10c6ac7ba1df70a",
    "ML20_500000_iALS": "2fedaba915056a651abb3229d8cfbf58e3c0b961eb78f14cbd20da7457bd7e55",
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
            relative = path.relative_to(root).as_posix()
            reviewed_core_transition = (relative == CORE_PATH
                and pin["sha256"] == PREVIOUS_CORE_SHA and inputs[path] == PINS[CORE_PATH])
            need(inputs[path] == pin["sha256"] or reviewed_core_transition,
                 "PLAN_INPUT_CHANGED: " + relative)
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
    need(all(complete.get(job) == sha for job, sha in COMPLETED.items()), "CONFIRMED_37_RESULTS_NOT_FOUND")
    return snapshot, len(complete)


def verify_installed(root):
    for relative, expected in PINS.items():
        need(file_sha(root / relative) == expected, "INSTALLED_VERSION_MISMATCH: " + relative)
    compatibility = json.loads((root / "scripts/pilot_queue_compat.json").read_text(encoding="utf-8"))
    need(compatibility["to"] == PREVIOUS_QUEUE_SHA, "LEGACY_QUEUE_COMPATIBILITY_MISMATCH")
    code_compatibility = json.loads((root / "scripts/pilot_code_compat.json").read_text(encoding="utf-8"))
    expected = dict(schema=1, purpose="EASE_CONTIGUOUS_LAYOUT_FIX",
        from_queue_sha256=PREVIOUS_QUEUE_SHA, to_queue_sha256=PINS["scripts/pilot_queue.py"],
        input_change=dict(path=CORE_PATH, from_sha256=PREVIOUS_CORE_SHA, to_sha256=PINS[CORE_PATH]))
    need(code_compatibility == expected, "EASE_CODE_COMPATIBILITY_MISMATCH")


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
    git.call("merge-base", "--is-ancestor", MINIMUM_BASE, remote)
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
    emit("START_MAG_LAUNCH_REQUESTED: open Research and read the full-study status; no pilot or training was started")
    emit("NEXT_ACTION: open Research and follow its Next action; use Download state ZIP when an audit is requested")


def main():
    source = Path(__file__).resolve()
    root = source.parent.parent if source.parent.name == "scripts" else source.parent
    logs = root / "logs"
    need(not logs.is_symlink(), "UNSAFE_LOG_DIRECTORY")
    logs.mkdir(exist_ok=True)
    stem = "student_update_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    log_path, receipt_path = logs / (stem + ".log"), logs / (stem + ".json")
    receipt = dict(purpose="Update the full-study site and preserve 37 confirmed results",
        start_utc=now(), minimum_release_base=MINIMUM_BASE, status="BLOCKED", exit=2,
        release_verification="fetched origin/main plus exact installed file hashes",
        native_site_acceptance="PENDING", scientific_launch="NOT_REQUESTED", network_writes="none")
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
        emit("MINIMUM_RELEASE_BASE: " + MINIMUM_BASE)
        try:
            need(os.name == "nt" and sys.version_info >= (3, 11), "WINDOWS_PYTHON_3_11_OR_NEWER_REQUIRED")
            update_and_open(root, emit, receipt)
            receipt.update(status="PASS_SITE_UPDATED", exit=0)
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
