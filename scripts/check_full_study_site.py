#!/usr/bin/env python3
"""Exercise the assembled full-study site and unchanged admission gate locally.

No training, timing calibration, downloads or native Windows execution.
Only torch startup metadata and booster startup metadata are substituted.
Use scripts/log_task.sh. --allow-unverified-manifest is for pre-manifest work.
"""
import argparse
import contextlib
from copy import deepcopy
from datetime import datetime, timezone
from html.parser import HTMLParser
import http.client
from http.server import ThreadingHTTPServer
import importlib.util
from importlib.machinery import ModuleSpec
import inspect
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import types
import uuid
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids, self.nav, self.scripts, self.sections = [], [], [], {}
        self.token = None

    def handle_starttag(self, tag, attributes):
        a = dict(attributes)
        if "id" in a:
            self.ids.append(a["id"])
        if tag == "section":
            self.sections[a["id"]] = a
        if tag == "button" and "data-go" in a:
            self.nav.append(a)
        if tag == "script" and "src" in a:
            self.scripts.append(a["src"])
        if tag == "meta" and a.get("name") == "mag":
            self.token = a.get("content")


def require(value, name):
    if not value:
        raise AssertionError(name)


def browser_checks(host, actual):
    """Use Chromium for the real blocked page; lifecycle replies are explicit fixtures."""
    from playwright.sync_api import sync_playwright
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    with tempfile.TemporaryDirectory(prefix="study_browser_", dir=ROOT / "logs") as folder, \
            patch.dict(os.environ, {"TMPDIR":folder, "TMP":folder, "TEMP":folder}), sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ.get("MAG_CHROMIUM", "/usr/bin/chromium"), headless=True,
                                    args=["--no-sandbox"])
        try:
            page = browser.new_page(viewport={"width":1280, "height":1000}, device_scale_factor=1)
            errors, requests = [], []
            page.on("pageerror", lambda failure: errors.append(str(failure)))
            page.on("request", lambda request: requests.append((request.method, request.url)))
            page.goto("http://" + host, wait_until="networkidle")
            page.get_by_text("Python подключён", exact=True).wait_for()
            require(page.locator("nav [data-go]").count() == 3, "browser_three_tabs")
            require(page.locator("#thesis").is_visible() and page.locator("#vStart").is_disabled(), "browser_blocked_gate")
            require(page.locator("#vNextActor").inner_text().endswith("студент"), "browser_next_developer")
            require(page.locator("#pilot, #real, #series, #history, #details, #pStart, #rStart, #start").count() == 0,
                    "obsolete_dom_absent")
            require(page.locator("#vEdition").input_value() == "A3", "default_a3")
            page.locator("#vEdition").select_option("A1")
            page.locator("#vArchive").wait_for()
            require(page.locator("#vStart").is_hidden() and page.locator("#vMeans tr").count() == 4, "archive_read_only")
            page.locator("#vEdition").select_option("A2")
            page.wait_for_function("document.querySelectorAll('#vMeans tr').length === 6")
            page.locator("#vEdition").select_option("A3")
            page.locator("#vStatusCard").wait_for()
            desktop = ROOT / "logs" / ("full_study_site_desktop_" + stamp + ".png")
            page.screenshot(path=str(desktop), full_page=True)
            page.locator('[data-go="datasets"]').click()
            require(page.locator("#datasets").is_visible() and not page.locator("#thesis").is_visible(), "data_navigation")
            page.locator('[data-go="instructions"]').click()
            require(page.get_by_text("1. Владелец · Ubuntu", exact=True).is_visible()
                    and page.get_by_text("2. Студент · Windows", exact=True).is_visible(), "role_instructions")
            page.set_viewport_size({"width":390, "height":844})
            require(page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "mobile_document_overflow")
            mobile = ROOT / "logs" / ("full_study_site_mobile_" + stamp + ".png")
            page.screenshot(path=str(mobile), full_page=True)
            require(not any(method == "POST" for method, _ in requests), "navigation_must_not_start_work")
            require(not any(any(x in url for x in ("/api/pilot", "/api/real", "/api/start")) for _, url in requests),
                    "no_legacy_api_polling")
            for view in ("datasets", "thesis"):
                page.locator('[data-go="' + view + '"]').click()
                require(page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "mobile_" + view)
            page.set_viewport_size({"width":1280, "height":1000})
            page.locator('[data-go="thesis"]').click()
            fixture = deepcopy(actual)
            fixture.update(state="READY", id="", error="", active="")
            fixture["admission"]["gate"] = dict(required=8, qualified=8, launch_allowed=True)
            fixture["admission"]["blockers"] = []
            fixture["admission"]["next_action"] = dict(actor="student", code="START_FULL_STUDY", text="Контроль интерфейса: полный допуск.")
            posted = []
            offline = [False]

            def reply(route):
                if offline[0]:
                    route.abort(); return
                request = route.request
                if request.method == "POST":
                    body = request.post_data_json
                    posted.append(body)
                    fixture["state"] = {"start":"RUNNING", "pause":"PAUSED", "resume":"RUNNING", "stop":"STOPPED"}[body["action"]]
                    fixture["id"] = "a" * 32
                route.fulfill(status=200, content_type="application/json", body=json.dumps(fixture))

            page.route("**/api/thesis", reply)
            page.locator("#vRefresh").click()
            page.wait_for_function("!document.getElementById('vStart').disabled")
            for button, expected in (("Start","RUNNING"), ("Pause","PAUSED"), ("Resume","RUNNING"), ("Stop","STOPPED")):
                page.locator("#v" + button).click()
                next_button = "Pause" if expected == "RUNNING" else "Resume"
                page.wait_for_function("id => !document.getElementById(id).disabled && !document.getElementById(id).hidden", arg="v" + next_button)
            require([body["action"] for body in posted] == ["start", "pause", "resume", "stop"], "scientific_ui_commands")
            require(all(body["id"] == "a" * 32 for body in posted[1:]), "same_scientific_run_id")
            fixture.update(state="READY", id="")
            fixture["admission"]["gate"]["launch_allowed"] = False
            page.locator("#vRefresh").click()
            page.wait_for_function("document.getElementById('vStart').disabled")
            offline[0] = True
            page.locator("#vRefresh").click()
            page.get_by_text("Нет связи с Python", exact=True).wait_for()
            require(page.locator("#vStart").is_disabled(), "offline_actions_disabled")
            offline[0] = False
            page.locator("#vRefresh").click()
            page.get_by_text("Python подключён", exact=True).wait_for()
            require(page.locator("#vError").is_hidden(), "connection_recovery_clears_error")
            require(not errors, "browser_javascript_errors:" + repr(errors))
            print("PASS: Chromium DOM/navigation/mobile; explicit fixture start/pause/resume/stop; denied gate and offline recovery")
            print("BROWSER_SCREENSHOTS:", desktop.relative_to(ROOT), mobile.relative_to(ROOT))
        finally:
            browser.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-unverified-manifest", action="store_true")
    parser.add_argument("--browser", action="store_true")
    options = parser.parse_args()
    sys.path[:0] = [str(ROOT / path) for path in
                   ("MAG_REAL/scripts", "checked/scripts", "scripts", "MAG_Handoff/app")]
    import boot
    import mag_numeric
    print("PURPOSE: assembled full-study HTTP, real controller startup, historical evidence and strict admission")
    print("MANIFEST:", "EXPLICIT_DEVELOPMENT_BYPASS" if options.allow_unverified_manifest else "VERIFIED")
    print("STARTUP_SUBSTITUTIONS: torch metadata/thread setter; native booster metadata")
    torch = types.ModuleType("torch")
    torch.__version__ = "startup-only-stub"
    torch.__spec__ = ModuleSpec("torch", loader=None)
    torch.set_num_threads = lambda value: None
    booster = types.SimpleNamespace(__name__="startup_booster", __version__="startup-only-stub")
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.dict(sys.modules, {"torch": torch}))
        stack.enter_context(patch.object(mag_numeric, "load_booster", lambda: booster))
        if options.allow_unverified_manifest:
            stack.enter_context(patch.object(boot, "verify", lambda root: None))
        spec = importlib.util.spec_from_file_location("full_study_site_under_test", ROOT / "MAG_REAL/scripts/webapp.py")
        webapp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(webapp)
        with patch.object(webapp.server, "main", lambda: None), patch.object(sys, "argv", [str(ROOT / "MAG_REAL/scripts/webapp.py")]):
            webapp.main()
        with tempfile.TemporaryDirectory(prefix="full_study_site_", dir=ROOT / "logs") as folder:
            store = webapp.server.Store(Path(folder) / "state")
            server = None
            worker = None
            try:
                parts = inspect.getclosurevars(webapp.server.Store.__init__).nonlocals
                for name in ("study", "real", "audit", "full", "pilot"):
                    require(not parts[name].busy(), "constructor_started_worker:" + name)
                study = parts["study"]
                require(study.component_evidence["evidence_current"] is False
                        and "MAG_REAL/scripts/ranking_core.py" in study.component_evidence["changed_paths"],
                        "historical_core_change_not_reported")
                print("PASS: actual Study startup accepts current code while marking historical component evidence")
                server = ThreadingHTTPServer(("127.0.0.1", 0), webapp.server.Handler)
                server.store, server.jobs = store, webapp.server.Jobs()
                worker = threading.Thread(target=lambda: server.serve_forever(poll_interval=.05), daemon=True)
                worker.start()
                host = "127.0.0.1:" + str(server.server_port)

                def request(path, payload=None, foreign=False):
                    headers, body = {}, None
                    if payload is not None:
                        headers.update({"Content-Type":"application/json", "X-Mag":webapp.server.TOKEN,
                            "Origin":"http://foreign.invalid" if foreign else "http://" + host})
                        body = json.dumps(payload).encode()
                    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
                    try:
                        connection.request("POST" if payload is not None else "GET", path, body=body, headers=headers)
                        response = connection.getresponse()
                        data = response.read(4 * 1024**2)
                        require(len(data) < 4 * 1024**2, "response_limit")
                        return response.status, data
                    finally:
                        connection.close()

                with patch.object(subprocess, "Popen", side_effect=AssertionError("UNEXPECTED_WORKER_LAUNCH")):
                    code, data = request("/")
                    page = Page(); page.feed(data.decode())
                    require(code == 200 and len(page.ids) == len(set(page.ids)), "home_and_unique_dom_ids")
                    require([a["data-go"] for a in page.nav] == ["thesis", "datasets", "instructions"], "three_required_navigation_items")
                    require(set(page.sections) == {"thesis", "datasets", "instructions"}
                            and "hidden" not in page.sections["thesis"]
                            and all("hidden" in page.sections[k] for k in ("datasets", "instructions")), "full_study_default")
                    require(page.scripts == ["/thesis.js"] and page.token == webapp.server.TOKEN, "isolated_ui_and_csrf")
                    require(all(label not in data.decode() for label in ("Части расчёта", "История демо", "Протокол демо", "Проверить все 122", "538 / 538")), "obsolete_controls_absent")
                    code, data = request("/thesis.js")
                    require(code == 200 and data == (ROOT / "MAG_REAL/web/thesis.js").read_bytes(), "actual_js_route")
                    print("PASS: one scientific interface; no pilot/demo/technical navigation or scripts")
                    code, data = request("/api/thesis")
                    value = json.loads(data)
                    admission = value["admission"]
                    require(code == 200 and value["state"] == "BLOCKED" and value["qualified"] == 0, "scientific_gate_unchanged")
                    require(admission["scope"] == dict(methods=122, combinations=538, blocks=68, operations=1214), "full_scope_contract")
                    require(admission["gate"] == dict(required=8, qualified=0, launch_allowed=False), "false_admission_forbidden")
                    require(admission["next_action"]["actor"] == "student"
                            and admission["next_action"]["code"] == "PENDING_NATIVE", "next_action_is_development")
                    require(admission["release"]["loader"]["status"] == "REGISTERED", "missing_release_is_explicit")
                    require(sum(x["operations"] for x in admission["phases"]) == 38, "phase_counts")
                    code, data = request("/api/thesis", {"action":"start", "id":"","edition":"A3"})
                    require(code == 409 and "проверки" in json.loads(data)["error"], "blocked_launch_rejected")
                    require(not study.busy() and study.snapshot()["done"] == 0, "no_scientific_work_started")
                    code, _ = request("/api/thesis", {"action":"start", "id":"","edition":"A3"}, foreign=True)
                    require(code == 403, "origin_guard_preserved")
                    require(value["pending"] == 114 and len(value["archives"]["A1"]) == 4 and len(value["archives"]["A2"])==6, "method_counts")
                    code, data = request("/api/a1.zip")
                    with zipfile.ZipFile(io.BytesIO(data)) as archive:
                        require(code == 200 and archive.testzip() is None and
                            set(archive.namelist()) == {"A1_completed.json", "A1_protocol.json", "A1_win203.json", "A1.json", "report.json", "metrics.csv", "freeze.json"} and
                            json.loads(archive.read("report.json"))["means"] == value["archives"]["A1"] and
                            len(archive.read("metrics.csv").splitlines()) == 31, "a1_summary")
                    code, data = request("/api/thesis.zip")
                    require(code == 200, "audit_export")
                    with zipfile.ZipFile(io.BytesIO(data)) as archive:
                        require("A3.json" in archive.namelist() and not any(n.startswith("A1") for n in archive.namelist()), "separate_audits")
                        exported = json.loads(archive.read("state.json"))
                        require(len(set(archive.namelist()))==len(archive.namelist()) and json.loads(archive.read("native_diagnostics.json"))["native"] == exported["native"], "unique_native_diagnostics")
                        require(exported["admission"]["scope"] == admission["scope"], "exported_admission_contract")
                        require(len(json.loads(archive.read("queue.json"))) == 38 and len(json.loads(archive.read("target_queue.json"))) == 1214, "exported_full_queue")
                    for edition in ("A1","A2","unregistered"):
                        require(request("/api/thesis",{"select":edition})[0]==409,"no_completed_start")
                    for edition,size in (("A3B",39),("A3C",29),("A3",38)):
                        require(request("/api/thesis",{"select":edition})[0]==200,"switch")
                        current=json.loads(request("/api/thesis")[1])
                        require(current["edition"]==edition and current["total"]==size and current["done"]==0,"separate_queue")
                        with zipfile.ZipFile(io.BytesIO(request("/api/thesis.zip?edition="+edition)[1])) as z:
                            require({f for f in z.namelist() if f.startswith(("A1","A2","A3"))}=={edition+".json",edition+"_protocol.json"},"separate_zip")
                    require(request("/api/thesis.zip?edition=A3C")[0]==409,"wrong_export")
                    with zipfile.ZipFile(io.BytesIO(request("/api/completed.zip")[1])) as z:
                        require(len(z.namelist())==13 and z.testzip() is None and len(z.read("A2/metrics.csv").splitlines())==51,"combined")
                    for endpoint in ("/api/pilot", "/api/real", "/api/status"):
                        code, _ = request(endpoint)
                        require(code == 200, "historical_endpoint_preserved:" + endpoint)
                    print("PASS: admission/export/full scope and legacy read endpoints preserved; no model starts")
                if options.browser:
                    browser_checks(host, value)
            finally:
                if server is not None:
                    server.shutdown(); server.server_close()
                if worker is not None:
                    worker.join(timeout=3)
                    require(not worker.is_alive(), "http_worker_shutdown")
                store.close()
    print("BOUNDARY: actual main/route/controller constructors; startup metadata stubs; no native Windows runtime, data download or training")
    print("STATUS: PASS_FULL_STUDY_SITE")


if __name__ == "__main__":
    main()
