#!/usr/bin/env python3
"""Build an owner-run, exact-commit GitHub update from committed project files.

Run from the repository root through scripts/log_task.sh. This builder does not
change Git refs or contact a remote. The generated updater performs publication
only when the owner runs it; --dry-run performs local checks and writes a log.
"""

import argparse
import base64
from datetime import datetime, timezone
import gzip
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import textwrap
import uuid
import zipfile


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = "0a373054308b1dda025dac0d2f8bbe406ca27180"


UPDATER = r'''#!/usr/bin/env python3
"""Owner-run update for faridlesosibirskfinland/project.

Owner on Ubuntu: extract UPDATE_MAG_Q10.py into the existing repository root.
Keep the downloaded ZIP outside the repository. Run: python3 UPDATE_MAG_Q10.py
UPDATE_MAG_Q10.cmd is an optional launcher for a Windows owner. The student
receives committed project changes through git pull --ff-only.

--dry-run performs local validation only. It writes one diagnostic log but does
not fetch, merge, or push. No mode resets, stashes, force-pushes, or creates a
commit. A failed push leaves the prepared local commit available for a retry.
"""

import argparse
import base64
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urlsplit
import uuid

BASE = __BASE__
TARGET = __TARGET__
BUNDLE_SHA256 = __BUNDLE_SHA256__
BUNDLE_SIZE = __BUNDLE_SIZE__
BUNDLE_DATA = """__BUNDLE_DATA__"""
ALLOWED_UNTRACKED = {"UPDATE_MAG_Q10.py", "UPDATE_MAG_Q10.cmd"}


class Blocked(RuntimeError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def redact(text, root):
    text = str(text).replace(str(root), ".")
    text = re.sub(r"(?i)(https?://)[^\s/@]+@", r"\1[REDACTED]@", text)
    text = re.sub(r"(?i)((?:proxy-)?authorization\s*:)\s*[^\r\n]+",
                  r"\1 [REDACTED]", text)
    text = re.sub(r"\b(?:ghp_|github_pat_)[A-Za-z0-9_]+", "[REDACTED]", text)
    return text


class Git:
    def __init__(self, root, emit):
        self.root, self.emit = root, emit
        self.env = dict(os.environ)
        for key in list(self.env):
            if key.startswith("GIT_TRACE") or key == "GIT_CURL_VERBOSE":
                self.env.pop(key)
        self.env["GIT_TERMINAL_PROMPT"] = "0"
        self.env["GIT_OPTIONAL_LOCKS"] = "0"

    def run(self, args, *, visible=True, allowed=(0,), timeout=180):
        if visible:
            self.emit("COMMAND: git " + " ".join(str(a) for a in args))
        output = []
        pending = queue.Queue()
        read_errors = []
        process = subprocess.Popen(["git", *map(str, args)], cwd=self.root,
                                   env=self.env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True,
                                   encoding="utf-8", errors="replace", bufsize=1)

        def listen():
            try:
                for line in process.stdout:
                    pending.put(line)
            except OSError as error:
                read_errors.append(type(error).__name__)
            finally:
                pending.put(None)

        reader = threading.Thread(target=listen, daemon=True)
        reader.start()
        deadline = time.monotonic() + timeout
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(args, timeout)
                try:
                    line = pending.get(timeout=min(remaining, 0.2))
                except queue.Empty:
                    continue
                if line is None:
                    break
                output.append(line)
                if visible:
                    self.emit(line.rstrip("\r\n"))
            code = process.wait(timeout=max(0.01, deadline - time.monotonic()))
            if read_errors:
                raise RuntimeError("Cannot read Git output: " + read_errors[0])
        except subprocess.TimeoutExpired:
            raise RuntimeError("Git command timed out: " + args[0]) from None
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            reader.join(timeout=2)
            process.stdout.close()
        if code not in allowed:
            raise RuntimeError("Git command failed: " + args[0]
                               + "; exit=" + str(code))
        return "".join(output), code

    def value(self, args):
        return self.run(args, visible=False)[0].strip()


def allowed_origin(url):
    expected = "faridlesosibirskfinland/project"
    value = url.rstrip("/")
    if value.lower().endswith(".git"):
        value = value[:-4]
    if value.lower().startswith("git@github.com:"):
        return value[len("git@github.com:"):].lower() == expected
    try:
        parsed = urlsplit(value)
        if parsed.query or parsed.fragment or parsed.password is not None:
            return False
        if parsed.hostname is None or parsed.hostname.lower() != "github.com":
            return False
        if parsed.path.strip("/").lower() != expected:
            return False
        if parsed.scheme == "https":
            return parsed.username is None and parsed.port in (None, 443)
        if parsed.scheme == "ssh":
            return parsed.username == "git" and parsed.port in (None, 22)
    except ValueError:
        return False
    return False


def validate_origin(git):
    for args in (["remote", "get-url", "--all", "origin"],
                 ["remote", "get-url", "--push", "--all", "origin"]):
        urls = git.value(args).splitlines()
        if len(urls) != 1 or not allowed_origin(urls[0]):
            raise Blocked("Origin must point only to github.com/"
                          "faridlesosibirskfinland/project; credentials in URLs "
                          "are not accepted. The configured URL is not logged.")


def ensure_clean(git):
    for args in (["diff", "--quiet", "--ignore-submodules=none", "--"],
                 ["diff", "--cached", "--quiet", "--ignore-submodules=none", "--"]):
        if git.run(args, visible=False, allowed=(0, 1))[1]:
            raise Blocked("Tracked or staged changes are present. Preserve them "
                          "before updating. No files have been reset or stashed.")
    raw = git.run(["ls-files", "--others", "--exclude-standard", "-z"],
                  visible=False)[0]
    untracked = [name for name in raw.split("\0") if name]
    for name in untracked:
        if name in ALLOWED_UNTRACKED:
            path = git.root / name
            if path.is_symlink() or not path.is_file():
                raise Blocked("An approved updater artifact must be a regular file, "
                              "not a symbolic link: " + json.dumps(name, ensure_ascii=True))
    unexpected = [name for name in untracked if name not in ALLOWED_UNTRACKED]
    if unexpected:
        for name in unexpected[:50]:
            git.emit("UNTRACKED: " + json.dumps(name, ensure_ascii=True))
        if len(unexpected) > 50:
            git.emit("UNTRACKED_REMAINING_COUNT: " + str(len(unexpected) - 50))
        raise Blocked("Untracked files outside the two updater files: "
                      + str(len(unexpected))
                      + ". Keep the downloaded ZIP outside the repository.")
    for name in ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD",
                 "rebase-merge", "rebase-apply", "BISECT_LOG"):
        candidate = Path(git.value(["rev-parse", "--git-path", name]))
        if not candidate.is_absolute():
            candidate = git.root / candidate
        if candidate.exists():
            raise Blocked("An unfinished Git operation is present: " + name)


def payload():
    packed = base64.b64decode("".join(BUNDLE_DATA.split()), validate=True)
    result = gzip.decompress(packed)
    if len(result) != BUNDLE_SIZE or hashlib.sha256(result).hexdigest() != BUNDLE_SHA256:
        raise Blocked("Embedded update is damaged. Request the original update file.")
    return result


def validate_local(git):
    root = git.root
    if not (root / ".git").exists():
        raise Blocked("Place the two updater files in the root of the existing "
                      "Git clone. An extracted source archive is not a clone.")
    top = Path(git.value(["rev-parse", "--show-toplevel"])).resolve()
    if top != root.resolve():
        raise Blocked("The updater must run at the repository root.")
    if git.value(["symbolic-ref", "--quiet", "--short", "HEAD"]) != "main":
        raise Blocked("Switch to the main branch before running this update.")
    validate_origin(git)
    ensure_clean(git)
    head = git.value(["rev-parse", "HEAD"])
    if head not in (BASE, TARGET):
        raise Blocked("Local main differs from the prepared base and target. "
                      "No automatic reconciliation is performed.")
    git.emit("LOCAL_HEAD: " + head)
    git.emit("PREPARED_BASE: " + BASE)
    git.emit("PREPARED_TARGET: " + TARGET)
    return head


def update(git, dry_run=False):
    head = validate_local(git)
    bundle_bytes = payload()
    git.emit("PAYLOAD_SHA256: " + BUNDLE_SHA256)
    if dry_run:
        git.emit("DRY_RUN: local checks passed; remote state is not checked; "
                 "no fetch, merge, or push was performed")
        return "DRY_RUN"
    git.run(["fetch", "--no-tags", "origin", "refs/heads/main"])
    remote = git.value(["rev-parse", "FETCH_HEAD^{commit}"])
    git.emit("FETCHED_MAIN: " + remote)
    if remote not in (BASE, TARGET):
        raise Blocked("Remote main has changed since this update was prepared. "
                      "Request a refreshed update; local files were not merged.")
    ensure_clean(git)
    if git.value(["rev-parse", "HEAD"]) != head:
        raise Blocked("Local HEAD changed during the check. Stop concurrent Git operations.")
    if head == TARGET and remote == TARGET:
        git.emit("NOOP: local and fetched remote main already match the target")
        return "NOOP"
    with tempfile.TemporaryDirectory(prefix="q10_update_", dir=git.root / "logs") as folder:
        bundle = Path(folder) / "update.bundle"
        with bundle.open("xb") as output:
            output.write(bundle_bytes)
        relative = bundle.relative_to(git.root).as_posix()
        git.run(["bundle", "verify", relative])
        refs = git.value(["bundle", "list-heads", relative]).splitlines()
        if refs != [TARGET + " HEAD"]:
            raise Blocked("The embedded bundle does not describe the expected commit.")
        if head == BASE:
            git.run(["fetch", "--no-tags", "--no-write-fetch-head", relative, "HEAD"])
            # Fetch without a destination ref installs the commit object. Merge
            # the fixed target explicitly, never a mutable remote/FETCH_HEAD.
            if git.value(["rev-parse", TARGET + "^{commit}"]) != TARGET:
                raise Blocked("The fetched commit differs from the prepared target.")
            git.run(["merge-base", "--is-ancestor", BASE, TARGET], visible=False)
            ensure_clean(git)
            if git.value(["rev-parse", "HEAD"]) != BASE:
                raise Blocked("Local HEAD changed before the fast-forward update.")
            git.run(["merge", "--ff-only", "--no-edit", TARGET])
    if git.value(["rev-parse", "HEAD"]) != TARGET:
        raise RuntimeError("Local main did not reach the prepared target.")
    ensure_clean(git)
    if remote != TARGET:
        git.run(["push", "origin", "HEAD:refs/heads/main"])
    actual = git.value(["ls-remote", "--exit-code", "origin", "refs/heads/main"])
    if actual.split() != [TARGET, "refs/heads/main"]:
        raise RuntimeError("Remote main does not match the target after publication. "
                           "The local commit is preserved.")
    git.emit("VERIFIED_REMOTE_MAIN: " + TARGET)
    return "PASS"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Publish the prepared MAG project update")
    parser.add_argument("--dry-run", action="store_true",
                        help="local checks only; write a log; no fetch/merge/push")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parent
    directory = root / "logs"
    if directory.is_symlink():
        print("ERROR: logs must not be a symbolic link", file=sys.stderr)
        return 2
    try:
        directory.mkdir(exist_ok=True)
        label = "github_update_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8] + ".log"
        log = (directory / label).open("x", encoding="utf-8", buffering=1)
    except OSError as error:
        print("ERROR: cannot create the update log: " + type(error).__name__, file=sys.stderr)
        return 1
    status, rc = "FAILED", 1
    with log:
        def emit(text):
            safe = redact(text, root)
            print(safe, flush=True)
            log.write(safe + "\n")
        emit("PURPOSE: Owner publication of the prepared MAG project update to GitHub")
        emit("START_UTC: " + now())
        emit("LOG: logs/" + label)
        try:
            status = update(Git(root, emit), dry_run=args.dry_run)
            rc = 0
        except Blocked as error:
            status, rc = "BLOCKED", 2
            emit("ERROR: " + str(error))
        except KeyboardInterrupt:
            status, rc = "INTERRUPTED", 130
            emit("ERROR: Interrupted. Existing commits and files are preserved.")
        except Exception as error:
            emit("ERROR: " + type(error).__name__ + ": " + str(error))
            emit("NEXT: Keep this log. If publication failed after the local update, "
                 "fix GitHub access and run the same updater again. Do not reset the clone.")
        finally:
            emit("FINISH_UTC: " + now())
            emit("STATUS: " + status + " EXIT: " + str(rc))
            emit("SEND_LOG: logs/" + label)
    return rc


if __name__ == "__main__":
    sys.exit(main())
'''


CMD = r'''@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
chcp 65001 >nul
set "MAG_Q10_UPDATER_DRY_RUN="
set "MAG_Q10_UPDATER_ARGS_INVALID="
if /I "%~1"=="--dry-run" set "MAG_Q10_UPDATER_DRY_RUN=1"
if not "%~1"=="" if not defined MAG_Q10_UPDATER_DRY_RUN set "MAG_Q10_UPDATER_ARGS_INVALID=1"
if not "%~2"=="" set "MAG_Q10_UPDATER_ARGS_INVALID=1"
powershell.exe -NoLogo -NoProfile -Command "$ErrorActionPreference='Continue'; $rc=1; $log=$null; function Emit([string]$s) { [Console]::WriteLine($s); if($log) { Add-Content -LiteralPath $log -Value $s -Encoding UTF8 -ErrorAction Stop } }; try { if(-not(Test-Path -LiteralPath 'logs' -PathType Container)) { New-Item -ItemType Directory -Path 'logs' -ErrorAction Stop | Out-Null }; $name='github_update_boot_'+(Get-Date -Format 'yyyyMMdd_HHmmss')+'_'+[guid]::NewGuid().ToString('N')+'.log'; $path=Join-Path 'logs' $name; New-Item -ItemType File -Path $path -ErrorAction Stop | Out-Null; $log=$path; Emit ('TASK=GITHUB_UPDATE_BOOT START='+(Get-Date -Format o)+' LOG='+$log); Emit 'PURPOSE: owner publication of the prepared Q10 update; capture runtime failures'; if($env:MAG_Q10_UPDATER_ARGS_INVALID -eq '1') { throw 'Only the optional --dry-run argument is supported.' }; if(-not(Test-Path -LiteralPath 'runtime\python.exe' -PathType Leaf)) { throw 'Missing embedded Python. Place both updater files in the complete Git clone root.' }; if(-not(Test-Path -LiteralPath 'UPDATE_MAG_Q10.py' -PathType Leaf)) { throw 'Missing UPDATE_MAG_Q10.py. Extract both updater files.' }; $pythonArgs=@(); if($env:MAG_Q10_UPDATER_DRY_RUN -eq '1') { $pythonArgs+= '--dry-run' }; $LASTEXITCODE=$null; & '.\runtime\python.exe' -I -X utf8 -B -u 'UPDATE_MAG_Q10.py' @pythonArgs 2>&1 | ForEach-Object { Emit ([string]$_) }; $rc=$LASTEXITCODE; if($null -eq $rc) { $rc=1 } } catch { $rc=1; Emit ('ERROR: '+$_.Exception.Message) } finally { $status='FAILED'; if($rc -eq 0) { $status='PASS' }; if($rc -eq 2) { $status='BLOCKED' }; if($rc -eq 130) { $status='INTERRUPTED' }; Emit ('END='+(Get-Date -Format o)+' STATUS='+$status+' EXIT='+$rc); if($log) { Emit ('BOOT_LOG='+$log) } }; exit $rc"
set "rc=%errorlevel%"
popd
if not defined MAG_UPDATE_NO_PAUSE pause
exit /b %rc%
'''


def git(args, root=ROOT):
    result = subprocess.run(["git", *args], cwd=root, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, encoding="utf-8",
                            errors="replace", timeout=120)
    if result.returncode:
        raise RuntimeError("git " + args[0] + " failed; exit=" + str(result.returncode))
    return result.stdout.strip()


def render_updater(base, target, bundle):
    replacements = {
        "__BASE__": repr(base),
        "__TARGET__": repr(target),
        "__BUNDLE_SHA256__": repr(hashlib.sha256(bundle).hexdigest()),
        "__BUNDLE_SIZE__": str(len(bundle)),
        "__BUNDLE_DATA__": "\n".join(textwrap.wrap(
            base64.b64encode(gzip.compress(bundle, mtime=0)).decode("ascii"), 88)),
    }
    result = UPDATER
    for key, value in replacements.items():
        result = result.replace(key, value)
    compile(result, "UPDATE_MAG_Q10.py", "exec")
    return result.encode("utf-8")


def build(base, output_directory, label="Q10"):
    if not re.fullmatch(r"[0-9a-f]{40}", base):
        raise ValueError("The base must be a full lowercase Git SHA-1 commit ID")
    if not re.fullmatch(r"[A-Z0-9]{2,20}", label):
        raise ValueError("The archive label must contain 2 to 20 uppercase letters or digits")
    if Path(git(["rev-parse", "--show-toplevel"])).resolve() != ROOT:
        raise RuntimeError("Run the builder in its Git repository")
    if git(["status", "--porcelain=v1", "--untracked-files=all"]):
        raise RuntimeError("Commit the complete reviewed delivery before building its updater")
    target = git(["rev-parse", "HEAD"])
    if target == base:
        raise RuntimeError("There are no committed changes after the selected base")
    git(["merge-base", "--is-ancestor", base, target])
    destination = (ROOT / output_directory).resolve()
    if not destination.is_relative_to(ROOT / "logs"):
        raise ValueError("The output directory must be within logs/")
    destination.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    archive = destination / ("MAG_" + label + "_UPDATE_" + stamp + ".zip")
    with tempfile.TemporaryDirectory(prefix="q10_bundle_", dir=destination) as folder:
        bundle_path = Path(folder) / "update.bundle"
        relative = bundle_path.relative_to(ROOT).as_posix()
        git(["bundle", "create", relative, base + "..HEAD"])
        git(["bundle", "verify", relative])
        if git(["bundle", "list-heads", relative]) != target + " HEAD":
            raise RuntimeError("Unexpected Git bundle refs")
        bundle = bundle_path.read_bytes()
        source = render_updater(base, target, bundle)
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED,
                             compresslevel=9) as output:
            output.writestr("UPDATE_MAG_Q10.py", source)
            output.writestr("UPDATE_MAG_Q10.cmd", CMD.replace("\n", "\r\n").encode("utf-8"))
        with zipfile.ZipFile(archive) as check:
            if check.testzip() is not None or set(check.namelist()) != {
                "UPDATE_MAG_Q10.py", "UPDATE_MAG_Q10.cmd"
            }:
                raise RuntimeError("Generated update archive failed its integrity check")
    print("BASE:", base)
    print("TARGET:", target)
    print("BUNDLE_SHA256:", hashlib.sha256(bundle).hexdigest())
    print("ARCHIVE:", archive.relative_to(ROOT).as_posix())
    print("ARCHIVE_SHA256:", hashlib.sha256(archive.read_bytes()).hexdigest())
    print("NEXT: Ubuntu owner extracts UPDATE_MAG_Q10.py into the existing clone root and runs python3 UPDATE_MAG_Q10.py")
    print("NETWORK_ACTIONS: none; repository refs and commits were not changed")
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=DEFAULT_BASE)
    parser.add_argument("--output-directory", default="logs")
    parser.add_argument("--label", default="Q10", help="Archive label; does not change the updater contract")
    args = parser.parse_args()
    try:
        build(args.base, args.output_directory, args.label)
    except Exception as error:
        print("ERROR:", type(error).__name__ + ":", str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
