"""Controller and HTTP-route controls with short, real fake-queue subprocesses.

No dataset is parsed and no model is trained. Fake files only exercise orchestration.
The HTTP test executes the production Interface class in a fixture host; it does
not bypass release checks to run the complete application.
"""

import ast
import contextlib
import copy
import ctypes
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit
import zipfile


PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "MAG_Handoff/app"), str(PROJECT / "MAG_REAL/scripts")]
SPEC = importlib.util.spec_from_file_location("pilot_control_under_test", PROJECT / "MAG_REAL/scripts/pilot_control.py")
control = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(control)


FAKE_QUEUE = r'''
import argparse, hashlib, json, os, sys, threading, time
from pathlib import Path
p=argparse.ArgumentParser()
for name in ('plan','state','budget-seconds','grace-seconds','memory-limit-mib','stop-file','summary','progress'):
    p.add_argument('--'+name,required=True)
p.add_argument('--watch-stdin',action='store_true')
a=p.parse_args()
root=Path.cwd()
behavior=json.loads((root/'behavior.json').read_text())['mode']
plan=json.loads(Path(a.plan).read_text())
keys=[job['id'] for job in plan['jobs']]
state=Path(a.state);state.mkdir(parents=True,exist_ok=True)
counter=state/'fixture_done.txt'
previous=int(counter.read_text()) if counter.exists() else 0
with (root/'calls.jsonl').open('a') as f:
    f.write(json.dumps({'budget':float(a.budget_seconds),'watch_stdin':a.watch_stdin,
                        'pid':os.getpid(),'state':a.state,'mode':behavior,
                        'utf8_mode':sys.flags.utf8_mode,'stdout_encoding':sys.stdout.encoding})+chr(10))
eof=threading.Event()
if a.watch_stdin:
    def watch():
        while os.read(sys.stdin.fileno(),1):
            pass
        eof.set()
    threading.Thread(target=watch,daemon=True).start()
def sha(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,
        separators=(',',':'),allow_nan=False).encode()).hexdigest()
def write(path,value):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value),encoding='utf-8');os.replace(temp,path)
def body(done,status,code):
    return dict(schema='MAG_PILOT_QUEUE_PART_1',purpose='CALIBRATION_ONLY',state=status,
        status=status,exit=code,plan_sha256=sha(plan),done=done,total=len(keys),active=None,
        elapsed_seconds=0.05,remaining_seconds=0,admission_changed=False,
        scientific_launch='BLOCKED',jobs={key:'COMPLETE' if i<done else 'PENDING' for i,key in enumerate(keys)},
        attempts=[dict(job_id=keys[min(done,len(keys)-1)],status='COMPLETE' if done else 'INTERRUPTED',
                       elapsed_seconds=0.05,reason=None)])
progress=body(previous,'RUNNING',0);progress['active']=keys[min(previous,len(keys)-1)]
write(a.progress,progress)
print('FAKE_QUEUE_STDOUT',flush=True)
print('FAKE_QUEUE_STDERR',file=sys.stderr,flush=True)
print('Очередь: проверка кодировки журнала',flush=True)
code=0;status='PART_COMPLETE';done=min(previous+1,len(keys))
if behavior in ('stop','hang'):
    end=time.monotonic()+10
    while time.monotonic()<end:
        if behavior=='stop' and (Path(a.stop_file).exists() or eof.is_set()):
            code=130;status='INTERRUPTED';done=previous;break
        time.sleep(0.01)
    else:
        code=1;status='FAILED';done=previous
elif behavior=='all':
    done=len(keys);status='ALL_COMPLETE'
elif behavior=='bad_exit':
    done=len(keys);status='ALL_COMPLETE';code=7
elif behavior=='missing':
    sys.exit(0)
time.sleep(0.03)
result=body(done,status,code)
if behavior=='bad_schema':result['schema']='OTHER'
if behavior=='bad_plan':result['plan_sha256']='0'*64
if behavior=='bad_count':result['done']=len(keys)+1
if behavior=='bad_jobs':
    result['jobs']={key:'UNKNOWN' for key in keys};result['done']=0
write(a.summary,result);write(a.progress,result)
if code==0:counter.write_text(str(done))
sys.exit(code)
'''.lstrip()


class PilotControllerChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="pilot_control_fixture_", dir=PROJECT / "logs")
        self.root = Path(self.temporary.name)
        for directory in ("scripts", "MAG_REAL/scripts", "MAG_REAL/science", "checked", "data/mag_verified_cache", "state"):
            (self.root / directory).mkdir(parents=True)
        for name in ("scripts/pilot_workload.py", "MAG_REAL/scripts/ranking_core.py", "MAG_REAL/scripts/boot.py"):
            (self.root / name).write_text("# Controller-only fixture; never executed as a model.\n", encoding="utf-8")
        (self.root / "scripts/pilot_queue.py").write_text(FAKE_QUEUE, encoding="utf-8")
        (self.root / "MAG_REAL/science/windows.json").write_text(json.dumps({
            "ML1": {"end": 1046454591}, "ML20": {"end": 1427784003}}), encoding="utf-8")
        (self.root / "checked/inputs.json").write_text("{}\n", encoding="utf-8")
        (self.root / "data/mag_verified_cache/ML1.zip").write_bytes(b"not a dataset; presence-only controller fixture")
        self.mode("part")
        self.pilot = control.Pilot(self.root, self.root / "state", executable=sys.executable)

    def tearDown(self):
        try:
            self.pilot.close()
        finally:
            self.temporary.cleanup()

    def mode(self, mode):
        (self.root / "behavior.json").write_text(json.dumps(dict(mode=mode)), encoding="utf-8")

    def calls(self):
        path = self.root / "calls.jsonl"
        return [json.loads(row) for row in path.read_text().splitlines()] if path.exists() else []

    def wait(self, predicate, timeout=4):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.01)
        self.fail("Fixture did not reach expected state before its short deadline")

    def command(self, action, *, hours=1.5, parts=1):
        request = dict(action=action, id=self.pilot.record["id"])
        if action != "stop":
            request.update(hours=hours, parts=parts)
        return self.pilot.command(request)

    def test_budget_parts_resume_and_api_shape(self):
        for hours, parts in ((0.5, 1), (12.1, 1), (1.5, 2), (3, 1), (1, 0), (1, True), (1, 13)):
            with self.subTest(hours=hours, parts=parts), self.assertRaises(control.Rejected):
                self.command("start", hours=hours, parts=parts)
        self.assertFalse(self.calls())
        self.command("start", hours=1, parts=2)
        self.wait(lambda: not self.pilot.busy())
        snap = self.pilot.snapshot()
        self.assertEqual((snap["state"], snap["parts_completed"], snap["done"]), ("PART_COMPLETE", 2, 2))
        self.assertEqual(len(self.calls()), 2)
        self.assertTrue(all(call["budget"] == 3600 and call["watch_stdin"] for call in self.calls()))
        self.assertIsInstance(snap["jobs"], list)
        self.assertEqual(len(snap["jobs"]), 20)
        self.assertEqual(snap["scientific_launch"], "BLOCKED")
        plan = json.loads((self.pilot.directory / snap["id"] / "plan.json").read_text())
        self.assertEqual({job["id"].split("_", 2)[2] for job in plan["jobs"]},
                         {"MostPopular", "ItemKNN", "iALS", "EASE", "BPR_MF"})
        self.assertEqual({int(job["id"].split("_")[1]) for job in plan["jobs"]}, set(control.PREFIXES))
        self.assertTrue(all(job["timeout_seconds"] <= 900 for job in plan["jobs"]))
        for job in plan["jobs"]:
            for pin in job["inputs"]:
                self.assertEqual(hashlib.sha256((self.root / pin["path"]).read_bytes()).hexdigest(), pin["sha256"])
        self.command("resume", hours=12, parts=3)
        self.wait(lambda: not self.pilot.busy())
        self.assertEqual(len(self.calls()), 5)
        self.assertTrue(all(call["budget"] == 43200 for call in self.calls()[2:]))
        self.assertEqual(self.pilot.snapshot()["parts_completed"], 3)
        time.sleep(0.05)
        self.assertEqual(len(self.calls()), 5, "controller started an unrequested part")

    def test_explicit_utf8_mode_and_non_ascii_child_output(self):
        # A real isolated subprocess must receive -X utf8; PYTHONUTF8 alone
        # is ignored by -I. This does not depend on the host locale.
        self.command("start")
        self.wait(lambda: not self.pilot.busy())
        self.assertEqual(self.pilot.snapshot()["state"], "PART_COMPLETE")
        call = self.calls()[0]
        self.assertEqual(call["utf8_mode"], 1)
        self.assertEqual(call["stdout_encoding"].lower().replace("-", ""), "utf8")
        area = self.pilot.directory / self.pilot.record["id"]
        part = next(area.glob("*_part01.log"))
        self.assertIn("Очередь: проверка кодировки журнала", part.read_text(encoding="utf-8"))

    def test_failed_queue_does_not_display_stale_active_job(self):
        self.mode("missing")
        self.command("start")
        self.wait(lambda: not self.pilot.busy())
        snapshot = self.pilot.snapshot()
        self.assertEqual(snapshot["state"], "ERROR")
        self.assertTrue(snapshot["can_resume"])
        self.assertEqual(snapshot["active"], "")
        self.assertEqual(snapshot["remaining_seconds"], 0)
        self.assertNotIn("RUNNING", {row["status"] for row in snapshot["jobs"]})

    def test_windows_snapshot_handle_shares_delete_and_closes(self):
        # Exercise the Win32 call/ownership contract with real local file
        # descriptors. Native Windows sharing semantics require student replay.
        path = self.root / "snapshot.json"
        path.write_text('{"message":"Готово"}\n', encoding="utf-8")
        descriptor = os.open(path, os.O_RDONLY)
        kernel = SimpleNamespace(CreateFileW=Mock(return_value=descriptor),
                                 CloseHandle=Mock(side_effect=os.close))
        adapter = Mock(side_effect=lambda handle, flags: handle)
        try:
            with patch.object(ctypes, "WinDLL", return_value=kernel, create=True), \
                    patch.dict(sys.modules, {"msvcrt": SimpleNamespace(open_osfhandle=adapter)}), \
                    patch.object(os, "O_BINARY", 0x8000, create=True), \
                    patch.object(os, "O_NOINHERIT", 0x80, create=True):
                result = control._read_windows_snapshot(path)
            self.assertEqual(json.loads(result), {"message": "Готово"})
            kernel.CreateFileW.assert_called_once_with(str(path), 0x80000000, 7, None, 3, 0x80, None)
            adapter.assert_called_once_with(descriptor, os.O_RDONLY | 0x8000 | 0x80)
            kernel.CloseHandle.assert_not_called()
            with self.assertRaises(OSError):
                os.fstat(descriptor)
        finally:
            try:
                os.close(descriptor)
            except OSError:
                pass

        # If conversion to a CRT descriptor fails, the raw handle still
        # belongs to this function and must be released exactly once.
        descriptor = os.open(path, os.O_RDONLY)
        kernel = SimpleNamespace(CreateFileW=Mock(return_value=descriptor),
                                 CloseHandle=Mock(side_effect=os.close))
        with patch.object(ctypes, "WinDLL", return_value=kernel, create=True), \
                patch.dict(sys.modules, {"msvcrt": SimpleNamespace(
                    open_osfhandle=Mock(side_effect=OSError("descriptor failure")))}), \
                patch.object(os, "O_BINARY", 0x8000, create=True), \
                patch.object(os, "O_NOINHERIT", 0x80, create=True), \
                self.assertRaisesRegex(OSError, "descriptor failure"):
            control._read_windows_snapshot(path)
        kernel.CloseHandle.assert_called_once_with(descriptor)
        with self.assertRaises(OSError):
            os.fstat(descriptor)

    def test_stop_busy_and_close(self):
        self.mode("stop")
        self.command("start")
        self.wait(lambda: bool(self.calls()))
        with self.assertRaises(control.Rejected):
            self.command("resume")
        with self.assertRaises(control.Rejected):
            self.pilot.export(self.pilot.record["id"])
        with self.assertRaises(control.Rejected):
            self.pilot.command(dict(action="stop", id="stale"))
        self.command("stop")
        self.wait(lambda: not self.pilot.busy())
        self.assertEqual(self.pilot.snapshot()["state"], "STOPPED")
        self.command("resume")
        self.wait(lambda: len(self.calls()) == 2)
        process = self.pilot.process
        self.pilot.close()
        self.assertFalse(self.pilot.busy())
        self.assertIsNotNone(process.poll())

    def test_stop_race_before_new_part_marker(self):
        self.mode("stop")
        reached, release = threading.Event(), threading.Event()
        original = self.pilot._plan

        class Area:
            def __init__(self, path):
                self.path = path

            def __truediv__(self, suffix):
                if str(suffix).endswith("_part01"):
                    reached.set()
                    if not release.wait(2):
                        raise RuntimeError("fixture barrier timeout")
                return self.path / suffix

        def delayed(run_id):
            area, plan = original(run_id)
            return Area(area), plan

        with patch.object(self.pilot, "_plan", delayed):
            self.command("start")
            try:
                self.assertTrue(reached.wait(2))
                self.command("stop")
            finally:
                release.set()
            self.wait(lambda: not self.pilot.busy())
        self.assertEqual(self.pilot.snapshot()["state"], "STOPPED")
        self.assertFalse(self.calls(), "a new queue launched after the stop request")

    def test_close_reaps_an_unresponsive_owned_queue(self):
        self.mode("hang")
        self.command("start")
        self.wait(lambda: bool(self.calls()))
        process = self.pilot.process
        with patch.object(control, "CLOSE_GRACE_SECONDS", 0.15), patch.object(control, "CLOSE_KILL_SECONDS", 0.5):
            self.pilot.close()
        self.assertIsNotNone(process.poll())
        self.assertFalse(self.pilot.busy())

    def test_summary_contract_rejects_false_success(self):
        for mode in ("bad_exit", "bad_schema", "bad_plan", "bad_count", "bad_jobs", "missing"):
            with self.subTest(mode=mode):
                # Each independent fixture gets its own controller state.
                self.pilot.close()
                self.pilot = control.Pilot(self.root, self.root / ("state_" + mode), executable=sys.executable)
                self.mode(mode)
                self.command("start")
                self.wait(lambda: not self.pilot.busy())
                self.assertEqual(self.pilot.snapshot()["state"], "ERROR")
                self.assertEqual(self.pilot.snapshot()["parts_completed"], 0)

    def test_export_checksums_and_changed_plan(self):
        self.command("start")
        self.wait(lambda: not self.pilot.busy())
        run_id = self.pilot.record["id"]
        data = self.pilot.export(run_id)
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            self.assertIsNone(archive.testzip())
            manifest = json.loads(archive.read("archive_manifest.json"))
            self.assertEqual(set(manifest["files"]), set(archive.namelist()) - {"archive_manifest.json"})
            for name, sha in manifest["files"].items():
                self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), sha)
            self.assertEqual(json.loads(archive.read("ui_state.json"))["scope"], "CALIBRATION_ONLY")
            logs = "\n".join(archive.read(n).decode() for n in archive.namelist() if n.endswith(".log"))
            self.assertIn("FAKE_QUEUE_STDOUT", logs)
            self.assertIn("FAKE_QUEUE_STDERR", logs)
            self.assertIn("FINISH_UTC", logs)
        with self.assertRaises(control.Rejected):
            self.pilot.export("../other")
        plan_path = self.pilot.directory / run_id / "plan.json"
        plan = json.loads(plan_path.read_text()); plan["jobs"][0]["timeout_seconds"] += 1
        control.atomic(plan_path, plan)
        with self.assertRaises(control.Rejected):
            self.command("resume")

    def test_index_validation_and_recovery(self):
        self.mode("stop"); self.command("start")
        self.wait(lambda: bool(self.calls()))
        running = copy.deepcopy(self.pilot.record)
        self.pilot.close()
        control.atomic(self.pilot.index, dict(body=running, sha256=control.digest(running)))
        self.pilot = control.Pilot(self.root, self.root / "state", executable=sys.executable)
        self.assertEqual(self.pilot.snapshot()["state"], "INTERRUPTED")
        self.assertTrue(self.pilot.snapshot()["can_resume"])
        self.mode("part"); self.command("resume")
        self.wait(lambda: not self.pilot.busy())
        self.assertEqual(self.pilot.snapshot()["state"], "PART_COMPLETE")
        for bad in ([], "invalid", {}, dict(running, total=-1)):
            with self.subTest(body=type(bad).__name__):
                control.atomic(self.pilot.index, dict(body=bad, sha256=control.digest(bad)))
                restored = control.Pilot(self.root, self.root / "state", executable=sys.executable)
                self.assertEqual(restored.snapshot()["state"], "INVALID")
                with self.assertRaises(control.Rejected):
                    restored.command(dict(action="start", id=restored.record["id"], hours=1, parts=1))
                restored.close()
        control.atomic(self.pilot.index, dict(body=running, sha256="0" * 64))
        restored = control.Pilot(self.root, self.root / "state", executable=sys.executable)
        self.assertEqual(restored.snapshot()["state"], "INVALID")
        restored.close()

    def test_real_http_routing_guards_and_export(self):
        self.mode("stop")
        tree = ast.parse((PROJECT / "MAG_REAL/scripts/webapp.py").read_text())
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        route = next(n for n in main.body if isinstance(n, ast.ClassDef) and n.name == "Interface")

        class Base(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def send(self, value, code=200, mime="application/json", filename=None):
                payload = value if isinstance(value, bytes) else json.dumps(value).encode()
                self.send_response(code)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers(); self.wfile.write(payload)

            def dispatch(self):
                try:
                    self.serve()
                except control.Rejected as exc:
                    self.send(dict(error=str(exc)), 409)

            do_GET = dispatch
            do_POST = dispatch

            def serve(self):
                self.send(dict(base=True))

        busy = {"other": False}
        component = SimpleNamespace(busy=lambda: busy["other"], guard=threading.RLock())
        environment = dict(server=SimpleNamespace(Handler=Base, TOKEN="fixture-token"),
            pilot=self.pilot, real=component, study=component, audit=component, full=component,
            jobs=SimpleNamespace(snapshot=lambda: {"running": False}), Rejected=control.Rejected,
            json=json, urlsplit=urlsplit, parse_qs=parse_qs)
        exec(compile(ast.Module(body=[route], type_ignores=[]), "production-pilot-http-route", "exec"), environment)
        listener = ThreadingHTTPServer(("127.0.0.1", 0), environment["Interface"])
        listener.store = SimpleNamespace(snapshot=lambda _: {"history": []})
        thread = threading.Thread(target=listener.serve_forever, kwargs=dict(poll_interval=0.01), daemon=True)
        thread.start()
        host = "127.0.0.1:" + str(listener.server_port)

        def request(method, path, body=None, headers=None):
            connection = http.client.HTTPConnection("127.0.0.1", listener.server_port, timeout=3)
            supplied = {"Host": host}
            if method == "POST":
                supplied.update(Origin="http://" + host, **{"X-Mag": "fixture-token", "Content-Type": "application/json"})
            supplied.update(headers or {})
            connection.request(method, path, json.dumps(body).encode() if body is not None else None, supplied)
            response = connection.getresponse(); payload = response.read(); code = response.status
            connection.close()
            return code, payload

        try:
            self.assertEqual(request("GET", "/api/pilot")[0], 200)
            self.assertEqual(request("GET", "/api/pilot", headers={"Host": "elsewhere"})[0], 403)
            command = dict(action="start", id="", hours=1, parts=1)
            self.assertEqual(request("POST", "/api/pilot", command, {"Origin": "http://elsewhere"})[0], 403)
            self.assertEqual(request("POST", "/api/pilot", command, {"X-Mag": "wrong"})[0], 403)
            self.assertEqual(request("POST", "/api/pilot", command)[0], 202)
            self.wait(lambda: bool(self.calls()))
            self.assertEqual(request("POST", "/api/start", {})[0], 409)
            self.assertEqual(request("POST", "/api/real", {})[0], 409)
            run_id = self.pilot.record["id"]
            self.assertEqual(request("GET", "/api/pilot.zip?id=" + run_id)[0], 409)
            busy["other"] = True  # Stopping the pilot must remain available.
            self.assertEqual(request("POST", "/api/pilot", dict(action="stop", id=run_id))[0], 202)
            self.wait(lambda: not self.pilot.busy())
            code, payload = request("GET", "/api/pilot.zip?id=" + run_id)
            self.assertEqual(code, 200)
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                self.assertIn("archive_manifest.json", archive.namelist())
        finally:
            listener.shutdown(); listener.server_close(); thread.join(timeout=2)


if __name__ == "__main__":
    print("PURPOSE: real pilot-controller subprocess and HTTP-route fixtures; no scientific series", flush=True)
    unittest.main(verbosity=2)
