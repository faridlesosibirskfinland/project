#!/usr/bin/env python3
"""Assemble the actual webapp.main and serve its actual Interface over loopback.

Use a checkout without ML1.zip / ML20.zip. All five controller classes and
their initializers are real; state is isolated in a temporary directory.
Only torch's startup metadata/set_num_threads and the native booster startup
version are substituted. No model or worker is executed. This is not a Windows
startup test or a browser test. The extracted-router regression is separate.

Default: python -I -X utf8 -B scripts/check_pilot_http.py
The explicit --allow-unverified-manifest switch is only for development before
the maintainer regenerates the delivery manifests; it never changes a file.
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
from html.parser import HTMLParser
import http.client
from http.server import ThreadingHTTPServer
import importlib.util
from importlib.machinery import ModuleSpec
import inspect
import json
from pathlib import Path
import sys
import tempfile
import threading
import traceback
import types
from unittest.mock import patch
import uuid

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise AssertionError(message)


class Tee:
    def __init__(self, screen, receipt):
        self.screen, self.receipt = screen, receipt

    def write(self, text):
        self.screen.write(text)
        self.receipt.write(text)
        self.flush()
        return len(text)

    def flush(self):
        self.screen.flush()
        self.receipt.flush()


class PageStructure(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids, self.sections, self.nav, self.scripts = [], {}, [], []
        self.token = None

    def handle_starttag(self, tag, attributes):
        attributes = dict(attributes)
        if "id" in attributes:
            self.ids.append(attributes["id"])
        if tag == "section" and "id" in attributes:
            self.sections[attributes["id"]] = attributes
        if tag == "button" and "data-go" in attributes:
            self.nav.append(attributes)
        if tag == "script" and "src" in attributes:
            self.scripts.append(attributes["src"])
        if tag == "meta" and attributes.get("name") == "mag":
            self.token = attributes.get("content")


def run_checks(allow_unverified):
    sys.path[:0] = [str(ROOT / path) for path in
                   ("MAG_REAL/scripts", "checked/scripts", "scripts", "MAG_Handoff/app")]
    import boot
    import mag_numeric

    torch = types.ModuleType("torch")
    torch.__version__ = "startup-only-stub"
    torch.__spec__ = ModuleSpec("torch", loader=None)
    thread_calls = []
    torch.set_num_threads = lambda value: thread_calls.append(value)
    booster = types.SimpleNamespace(__name__="booster_startup_stub", __version__="startup-only-stub")
    print("STARTUP_SUBSTITUTIONS: torch metadata/set_num_threads; native booster version only")
    print("MANIFEST_VERIFICATION:", "BYPASSED_EXPLICIT_TEST_FLAG" if allow_unverified else "REAL_BOOT_VERIFY")
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.dict(sys.modules, {"torch": torch}))
        stack.enter_context(patch.object(mag_numeric, "load_booster", lambda: booster))
        if allow_unverified:
            stack.enter_context(patch.object(boot, "verify", lambda root: None))
        spec = importlib.util.spec_from_file_location("pilot_http_webapp", ROOT / "MAG_REAL/scripts/webapp.py")
        webapp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(webapp)  # Actual module initialization and default boot.verify.
        original_argv = sys.argv[:]
        try:
            # Capture only the blocking host loop. main still installs its real
            # Interface and WithReal classes, imports and constructs real Jobs.
            with patch.object(webapp.server, "main", lambda: None):
                sys.argv = [str(ROOT / "MAG_REAL/scripts/webapp.py")]
                webapp.main()
        finally:
            sys.argv = original_argv
        require(thread_calls == [1], "torch startup hook differs")
        with tempfile.TemporaryDirectory(prefix="pilot_http_state_", dir=ROOT / "logs") as folder:
            state_path = Path(folder) / "state"
            store = webapp.server.Store(state_path)
            try:
                components = inspect.getclosurevars(webapp.server.Store.__init__).nonlocals
                expected = {"real": ("queue_real", "Real"), "study": ("thesis", "Study"),
                            "audit": ("preflight_core", "Preflight"), "full": ("full_core", "FullInputs"),
                            "pilot": ("pilot_control", "Pilot")}
                for name, kind in expected.items():
                    component = components[name]
                    require((type(component).__module__, type(component).__name__) == kind,
                            "A production controller was replaced: " + name)
                    require(not component.busy(), "A constructor started a worker: " + name)
                print("PASS: full_main_real_controllers", ", ".join(kind[1] for kind in expected.values()))
                pilot = components["pilot"]
                require(all(source["status"] == "MISSING" for source in pilot.sources()),
                        "This bounded smoke check requires a cache-free checkout; no worker was started")
                server = ThreadingHTTPServer(("127.0.0.1", 0), webapp.server.Handler)
                server.store, server.jobs = store, webapp.server.Jobs()
                worker = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.05), daemon=True)
                worker.start()
                host = "127.0.0.1:" + str(server.server_port)

                def request(path, payload=None, origin=None):
                    headers = {}
                    body = None
                    if payload is not None:
                        body = json.dumps(payload).encode("utf-8")
                        headers.update({"Content-Type": "application/json", "Origin": origin or "http://" + host,
                                        "X-Mag": webapp.server.TOKEN})
                    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                    try:
                        connection.request("POST" if payload is not None else "GET", path, body=body, headers=headers)
                        response = connection.getresponse()
                        raw = response.read(2 * 1024**2)
                        require(len(raw) < 2 * 1024**2, "Unexpectedly large HTTP response")
                        return response.status, dict(response.headers), raw
                    finally:
                        connection.close()

                try:
                    # A mistaken acceptance must not start any native worker.
                    with patch("subprocess.Popen", side_effect=AssertionError("UNEXPECTED_WORKER_LAUNCH")):
                        code, headers, raw = request("/")
                        require(code == 200 and headers["Content-Type"].startswith("text/html"), "home route failed")
                        page = PageStructure()
                        text = raw.decode("utf-8")
                        page.feed(text)
                        require(len(page.ids) == len(set(page.ids)), "Duplicate IDs after fragment integration")
                        require("pilot" in page.sections and "hidden" not in page.sections["pilot"], "Pilot is not default panel")
                        require(all("hidden" in page.sections[name] for name in ("real", "thesis", "datasets")),
                                "Another panel starts visible")
                        require([item["data-go"] for item in page.nav if "on" in item.get("class", "").split()] == ["pilot"],
                                "Active navigation does not select pilot")
                        require(page.token == webapp.server.TOKEN, "CSRF meta differs from actual server token")
                        require(page.scripts.index("/app.js") < page.scripts.index("/pilot.js"), "api loads after pilot UI")
                        require(all(name in text for name in ("MostPopular", "ItemKNN", "iALS", "EASE", "BPR-MF", "ML1", "ML20")),
                                "Registered workload not shown")
                        for path, file in [("/pilot.js", ROOT / "MAG_REAL/web/pilot.js")]:
                            code, headers, raw = request(path)
                            require(code == 200 and raw == file.read_bytes(), "HTTP does not serve the delivered JavaScript")
                            require(headers["Content-Type"].startswith("text/javascript"), "JavaScript MIME differs")
                        code, _, raw = request("/app.js")
                        require(code == 200 and b"['pilot','real','thesis','datasets','series','history','details']" in raw,
                                "Navigation handler omits pilot")
                        print("PASS: integrated_default_panel_scripts_navigation")

                        code, _, raw = request("/api/pilot")
                        status = json.loads(raw)
                        require(code == 200 and status["state"] == "IDLE" and status["id"] == "", "Pilot initial API differs")
                        require(status["hours_per_part"] == 1.5 and status["parts_requested"] == 1, "Pilot defaults differ")
                        require(status["report_ready"] is False and status["can_resume"] is False, "Idle actions incorrectly enabled")
                        require(isinstance(status["jobs"], list) and isinstance(status["sources"], list), "UI collection contract differs")
                        require({item["profile"] for item in status["sources"]} == {"ML1", "ML20"}, "Dataset scope differs")
                        code, _, raw = request("/api/thesis")
                        scientific = json.loads(raw)
                        require(code == 200 and scientific["state"] == "BLOCKED" and scientific["qualified"] == 0,
                                "Pilot integration changed scientific admission")
                        print("PASS: actual_initial_api_and_scientific_gate")

                        payload = dict(action="start", id="", hours=12, parts=1)
                        code, _, raw = request("/api/pilot", payload)
                        require(code == 409 and "Первый запуск" in json.loads(raw)["error"], "First budget not rejected by real Pilot")
                        payload["hours"] = 1.5
                        code, _, raw = request("/api/pilot", payload)
                        require(code == 409 and "Нет локальных ML1.zip и ML20.zip" in json.loads(raw)["error"],
                                "Missing cache not rejected before worker launch")
                        code, _, _ = request("/api/pilot", payload, origin="http://foreign.invalid")
                        require(code == 403, "Actual assembled server accepted foreign Origin")
                        code, _, raw = request("/api/pilot", dict(action="stop", id=""))
                        require(code == 202 and json.loads(raw)["state"] == "IDLE", "Idle stop is not safe")
                        code, _, _ = request("/api/pilot.zip?id=invalid")
                        require(code == 409, "Invalid export ID accepted")
                        require(not pilot.busy() and pilot.snapshot()["state"] == "IDLE", "Safe HTTP checks launched a job")
                        print("PASS: real_controller_safe_refusals_no_worker")
                finally:
                    server.shutdown()
                    worker.join(timeout=3)
                    server.server_close()
                    require(not worker.is_alive(), "HTTP server did not stop")
            finally:
                store.close()
    print("CONTROLS_HTTP: 4 / 4")
    print("BOUNDARY: actual webapp.main/Interface/controllers; startup dependency stubs; no browser, Windows runtime, data download or fit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-unverified-manifest", action="store_true")
    options = parser.parse_args()
    (ROOT / "logs").mkdir(exist_ok=True)
    token = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    log = ROOT / "logs" / ("pilot_http_" + token + ".log")
    code = 1
    with log.open("x", encoding="utf-8") as receipt:
        with contextlib.redirect_stdout(Tee(sys.stdout, receipt)), contextlib.redirect_stderr(Tee(sys.stderr, receipt)):
            print("PURPOSE: assembled webapp.main HTTP smoke in isolated state")
            print("START_UTC:", datetime.now(timezone.utc).isoformat())
            print("LOG:", log.relative_to(ROOT))
            try:
                run_checks(options.allow_unverified_manifest)
                code = 0
            except Exception:
                traceback.print_exc()
            print("FINISH_UTC:", datetime.now(timezone.utc).isoformat())
            label = "PASS_HTTP_MANIFEST_BYPASSED" if options.allow_unverified_manifest else "PASS_HTTP"
            print("STATUS:", label if code == 0 else "FAIL", "EXIT:", code)
            print("SEND_LOG:", log.relative_to(ROOT))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
