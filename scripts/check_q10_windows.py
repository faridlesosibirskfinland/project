"""Run the Q10 HTTP handoff check in an isolated copy using installed MAG Python.

No package installation, dataset check, scientific run or production database access.
The result is technical evidence. Browser rendering and owner acceptance stay open.
"""
from __future__ import annotations

import contextlib
from datetime import datetime
import hashlib
from html.parser import HTMLParser
import io
import json
import os
from pathlib import Path, PurePosixPath
import platform
import queue
import re
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile


ROOT = Path(__file__).resolve().parents[1]
HTTP_LIMIT = 12 * 1024 * 1024


class Blocked(RuntimeError):
    """The target environment is not ready for this check."""


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Tee:
    def __init__(self, stream, log, root):
        self.stream, self.log = stream, log
        self.root = str(root)
        self.guard = threading.RLock()

    def write(self, text):
        safe = text.replace(self.root + os.sep, "")
        with self.guard:
            self.stream.write(safe)
            self.stream.flush()
            self.log.write(safe)
            self.log.flush()
        return len(text)

    def flush(self):
        with self.guard:
            self.stream.flush()
            self.log.flush()


def git(root, *args):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0")
    result = subprocess.run(
        ["git", *args], cwd=root, env=env, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
        timeout=30,
    )
    if result.returncode:
        raise Blocked("Git inspection failed; use a complete Git working copy.")
    return result.stdout.strip()


def safe_relative(name):
    path = PurePosixPath(name)
    require(
        bool(path.parts) and not path.is_absolute()
        and ".." not in path.parts and ":" not in name and "\\" not in name
        and path.parts[0] not in {".git", "data"}
        and not name.startswith(("MAG_Handoff/state/", "MAG_REAL/env313_", "MAG_REAL/wheels/")),
        "Unsafe release path",
    )
    return path


def ordinary_file(root, relative):
    path = root / relative
    require(path.is_file(), "Missing release file: " + str(relative))
    current = path
    while current != root:
        require(not current.is_symlink(), "Linked release file: " + str(relative))
        if hasattr(current, "is_junction"):
            require(not current.is_junction(), "Junction in release path")
        current = current.parent
    return path


def copy_release(root, destination):
    """Verify shipped bytes and copy them; never repair the source checkout."""
    manifest_path = ordinary_file(root, PurePosixPath("SHA256SUMS"))
    manifest = manifest_path.read_bytes()
    observed = {"SHA256SUMS": sha(manifest)}
    normalized = 0
    for line in manifest.decode("utf-8").splitlines():
        require(bool(re.fullmatch(r"[0-9a-f]{64}  .+", line)), "Malformed release manifest")
        expected, name = line[:64], line[66:]
        relative = safe_relative(name)
        require(name not in observed, "Duplicate release path")
        data = ordinary_file(root, relative).read_bytes()
        observed[name] = sha(data)
        payload = data
        if sha(payload) != expected and b"\x00" not in payload:
            lf = payload.replace(b"\r\n", b"\n")
            candidates = (lf, lf.replace(b"\n", b"\r\n"))
            payload = next((value for value in candidates if sha(value) == expected), data)
            normalized += int(payload != data)
        require(sha(payload) == expected, "VERSION_MISMATCH " + name)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as output:
            output.write(payload)
        require(file_sha(target) == expected, "COPY_MISMATCH " + name)
    with (destination / "SHA256SUMS").open("xb") as output:
        output.write(manifest)
    print("RELEASE_FILES", len(observed) - 1, "TEMP_EOL_NORMALIZED", normalized)
    return observed


def installed_python(root, manifest_root=None):
    scripts = (manifest_root or root) / "MAG_REAL/scripts"
    original = json.loads((scripts / "original.json").read_text(encoding="utf-8"))
    signature = sha((
        file_sha(scripts / "wheels.json")
        + json.dumps({key: value for key, value in original.items()
                      if key.startswith("runtime/")}, sort_keys=True)
    ).encode())
    environment = root / "MAG_REAL" / ("env313_" + signature[:16])
    executable = environment / "python.exe"
    ready = environment / "READY"
    if not executable.is_file() or not ready.is_file():
        raise Blocked("Prepared MAG Python is missing. Run START_MAG.cmd once, close it, then run CHECK_Q10.cmd.")
    ordinary_file(root, executable.relative_to(root))
    ordinary_file(root, ready.relative_to(root))
    if ready.read_text() != signature:
        raise Blocked("The prepared MAG Python signature does not match this release.")
    return executable, signature


def loopback_url(value):
    parsed = urllib.parse.urlsplit(value)
    require(parsed.scheme == "http" and parsed.hostname == "127.0.0.1"
            and parsed.username is None and parsed.password is None
            and parsed.port is not None and 0 < parsed.port < 65536
            and parsed.path == "/" and not parsed.query and not parsed.fragment,
            "Invalid local server address")
    return value


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError("Unexpected HTTP redirect")


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.token = None
        self.ids = {}
        self.text = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "meta" and attrs.get("name") == "mag":
            self.token = attrs.get("content")
        if "id" in attrs:
            self.ids[attrs["id"]] = (tag, attrs)

    def handle_data(self, data):
        self.text.append(data)


def request(opener, base, path, body=None, token=None):
    headers = {}
    payload = None
    if body is not None:
        headers = {"Origin": base.rstrip("/"), "X-Mag": token,
                   "Content-Type": "application/json"}
        payload = json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=payload, headers=headers)
    try:
        response = opener.open(req, timeout=30)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        data = response.read(HTTP_LIMIT + 1)
        require(len(data) <= HTTP_LIMIT, "HTTP response exceeds the check limit")
        return response.status, data


def blocked_snapshot(data):
    expected = {"state": "BLOCKED", "id": "", "qualified": 0,
                "reviewed_release": False, "pending": 122, "done": 0, "total": 1214}
    for key, value in expected.items():
        require(data.get(key) == value, "Unexpected scientific state: " + key)
    require(data.get("audit", {}).get("state") == "IDLE", "Input audit unexpectedly active")
    require(data.get("full", {}).get("state") == "IDLE", "Full inputs unexpectedly active")


def validate_audit(payload):
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        infos = archive.infolist()
        names = {item.filename for item in infos}
        require(len(infos) == len(names) <= 200, "Invalid audit entry count")
        require(sum(item.file_size for item in infos) <= 50 * 1024 * 1024, "Audit too large")
        require(archive.testzip() is None, "Damaged audit archive")
        required = {"PROTOCOL.md", "README_RU.md", "methods.csv", "coverage.csv",
                    "contracts538.json", "cells.csv", "tasks.csv", "full_keys.json",
                    "full_sources.json", "q10.json", "queue.json", "stage.json",
                    "ks_windows.json"}
        require(required <= names and "results.json" not in names, "Incomplete or unexpected scientific audit")
        def read(name):
            return json.loads(archive.read(name))
        require(len(read("q10.json")["records"]) == 24, "Q10 registry count")
        require(len(read("queue.json")) == 1214, "Scientific queue count")
        require(len(read("stage.json")["cells"]) == 538, "Stage coverage count")
        require(len(read("full_keys.json")) == 35, "Full input key count")
        require(len(read("full_sources.json")) == 5, "Full source count")
        require(read("ks_windows.json")["admission"] is False, "Unexpected KS admission")


def check_http(base):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    status, payload = request(opener, base, "")
    require(status == 200, "Home page unavailable")
    page = Page()
    page.feed(payload.decode("utf-8"))
    require(page.token and len(page.token) < 200, "Session token missing")
    text = " ".join(page.text)
    require("43 метода" in text and "35 сочетаний" in text, "Q10 labels missing")
    require({"vOpenMethods", "vOpenData"} <= set(page.ids), "Q10 navigation markup missing")
    for name in ("vStart", "vResume"):
        require(name in page.ids and "disabled" in page.ids[name][1], "Scientific button is enabled")
    status, payload = request(opener, base, "thesis.js")
    require(status == 200 and len(payload) > 100, "Thesis JavaScript unavailable")
    status, payload = request(opener, base, "api/thesis")
    require(status == 200, "Scientific status unavailable")
    blocked_snapshot(json.loads(payload))
    status, payload = request(opener, base, "api/thesis-methods")
    require(status == 200, "Method registry unavailable")
    methods = json.loads(payload)
    require(len(methods) == len({row["method"] for row in methods}) == 122, "Method count")
    require(all(row.get("admission") == "PENDING" for row in methods), "Unexpected method admission")
    require(sum(bool(row.get("engine_control")) for row in methods) == 43, "Method review count")
    require(sum(len(row.get("coverage", [])) for row in methods) == 538, "Coverage count")
    print("PASS HTTP markup, 122 methods, 43 reviews, 538 technical keys")
    for action in ("start", "resume"):
        status, payload = request(opener, base, "api/thesis",
                                  {"action": action, "id": ""}, page.token)
        error = json.loads(payload).get("error", "")
        require(status == 409 and "122" in error and "538" in error,
                "Scientific gate did not reject " + action)
    status, payload = request(opener, base, "api/thesis")
    require(status == 200, "Scientific status unavailable after gate check")
    blocked_snapshot(json.loads(payload))
    print("PASS authenticated scientific start/resume denied; 0/122 admission")
    status, audit = request(opener, base, "api/thesis.zip")
    require(status == 200, "Audit export unavailable")
    validate_audit(audit)
    print("PASS audit ZIP, 35 full-input keys, 5 sources, no scientific results")
    return audit


def check_server(executable, temporary):
    state = temporary / "q10-test-state"
    command = [str(executable), "-I", "-X", "utf8", "-B", "-u",
               str(temporary / "MAG_REAL/scripts/webapp.py"), "--port", "0",
               "--no-browser", "--watch-stdin", "--state", str(state)]
    ready = queue.Queue()
    process = subprocess.Popen(command, cwd=temporary, stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace", bufsize=1)

    def listen():
        try:
            for line in process.stdout:
                if line.startswith("MAG_URL="):
                    ready.put(line.strip().split("=", 1)[1])
                else:
                    print("SERVER", line.rstrip().replace(str(temporary), "<isolated-copy>"))
        finally:
            ready.put(None)

    reader = threading.Thread(target=listen, daemon=True)
    reader.start()
    cleanup_error = None
    try:
        try:
            address = ready.get(timeout=90)
        except queue.Empty as error:
            raise RuntimeError("Server startup timed out") from error
        require(address is not None, "Server exited before becoming ready")
        audit = check_http(loopback_url(address))
    finally:
        if process.poll() is None:
            try:
                process.stdin.write("stop\n")
                process.stdin.flush()
            except (BrokenPipeError, OSError):
                pass
        if process.stdin:
            with contextlib.suppress(BrokenPipeError, OSError):
                process.stdin.close()
        try:
            code = process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            cleanup_error = "Server did not stop gracefully"
            process.terminate()
            try:
                code = process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                code = process.wait(timeout=10)
        reader.join(timeout=5)
        process.stdout.close()
        if cleanup_error:
            raise RuntimeError(cleanup_error)
        require(code == 0, "Server exit code " + str(code))
    print("PASS isolated server stopped normally")
    return audit


def main(root=ROOT):
    root = root.resolve()
    directory = root / "logs"
    directory.mkdir(exist_ok=True)
    stem = "q10_windows_" + datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]
    log_path = directory / (stem + ".log")
    receipt = {"purpose": "Q10 technical Windows handoff", "start": now(),
               "platform": platform.system(), "controller_python": platform.python_version(),
               "visual_browser_check": "NOT_PERFORMED", "owner_acceptance": "NOT_RECORDED",
               "scientific_run": "NOT_PERFORMED"}
    code = 1
    audit = None
    original = None
    head = None
    with log_path.open("x", encoding="utf-8", buffering=1) as log:
        tee = Tee(sys.stdout, log, root)
        with contextlib.redirect_stdout(tee), contextlib.redirect_stderr(tee):
            print("TASK=Q10_WINDOWS START=" + receipt["start"], "LOG=logs/" + log_path.name)
            print("PURPOSE: isolated Windows HTTP and audit check; no scientific run")
            try:
                if os.name != "nt":
                    raise Blocked("Run CHECK_Q10.cmd on the student's Windows machine.")
                if git(root, "status", "--porcelain", "--untracked-files=no"):
                    raise Blocked("Tracked files are modified. Preserve changes before updating the working copy.")
                head = git(root, "rev-parse", "HEAD")
                receipt["commit"] = head
                print("COMMIT", head)
                with tempfile.TemporaryDirectory(prefix="mag-q10-") as temporary_name:
                    temporary = Path(temporary_name)
                    original = copy_release(root, temporary)
                    executable, signature = installed_python(root, temporary)
                    receipt["runtime_signature"] = signature
                    receipt["manifest_sha256"] = original["SHA256SUMS"]
                    print("RUNTIME_SIGNATURE", signature)
                    audit = check_server(executable, temporary)
                code = 0
            except Blocked as error:
                code = 2
                receipt["error"] = str(error)
                print("BLOCKED", error)
            except KeyboardInterrupt:
                code = 130
                receipt["error"] = "Interrupted by operator"
                print("INTERRUPTED")
            except Exception as error:
                receipt["error"] = type(error).__name__ + ": " + str(error)
                print("ERROR", receipt["error"])
            finally:
                if original is not None:
                    try:
                        for name, digest in original.items():
                            require(file_sha(ordinary_file(root, safe_relative(name))) == digest,
                                    "Source checkout changed: " + name)
                        require(git(root, "rev-parse", "HEAD") == head, "Git HEAD changed")
                        require(not git(root, "status", "--porcelain", "--untracked-files=no"),
                                "Tracked working copy changed")
                        print("PASS source files and Git HEAD unchanged")
                        receipt["source_unchanged"] = True
                    except Exception as error:
                        code = 1
                        receipt["source_unchanged"] = False
                        receipt["error"] = type(error).__name__ + ": " + str(error)
                        print("ERROR", receipt["error"])
                receipt.update(end=now(), exit=code,
                               status={0: "PASS_TECHNICAL", 2: "BLOCKED", 130: "INTERRUPTED"}.get(code, "FAIL"))
                print("END=" + receipt["end"], "STATUS=" + receipt["status"], "EXIT=" + str(code))
            archive_path = directory / (stem + ".zip")
            created_archive = False
            try:
                with archive_path.open("xb") as archive_file:
                    created_archive = True
                    with zipfile.ZipFile(archive_file, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                        archive.writestr("result.json", json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
                        archive.write(log_path, "check.log")
                        if audit is not None:
                            archive.writestr("MAG_VKR_AUDIT.zip", audit)
            except Exception as error:
                code = 1
                print("ERROR saving report:", type(error).__name__, str(error))
                if created_archive:
                    try:
                        archive_path.unlink()
                    except OSError:
                        print("INCOMPLETE_ARCHIVE: do not use", archive_path.name)
                print("END=" + now(), "STATUS=FAIL EXIT=1")
                print("SEND_LOG=logs/" + log_path.name)
            else:
                print("SEND_ARCHIVE=logs/" + archive_path.name)
                print("Browser rendering and owner acceptance require a separate native review.")
    return code


if __name__ == "__main__":
    sys.exit(main())
