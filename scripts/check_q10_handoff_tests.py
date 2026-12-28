"""Maintainer tests for the new handoff client; no model training or data reads.

Run from the root with scripts/log_task.sh. The HTTP fixture uses the real Study
and real export, while the full webapp/Windows runtime remains a field check.
"""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest import mock
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / item) for item in
                ("scripts", "MAG_REAL/scripts", "MAG_Handoff/app", "checked/scripts")]
import check_q10_windows as client
from boot import read
from full_core import FullInputs
from preflight_core import Preflight
from store import Rejected
from thesis import Study


class CopyTests(unittest.TestCase):
    def test_crlf_normalization_is_confined_to_copy(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name) / "source"
            root.mkdir()
            target = Path(name) / "target"
            target.mkdir()
            original = b"one\r\ntwo\r\n"
            (root / "sample.txt").write_bytes(original)
            (root / "SHA256SUMS").write_text(
                client.sha(b"one\ntwo\n") + "  sample.txt\n", encoding="utf-8")
            observed = client.copy_release(root, target)
            self.assertEqual((root / "sample.txt").read_bytes(), original)
            self.assertEqual((target / "sample.txt").read_bytes(), b"one\ntwo\n")
            self.assertEqual(observed["sample.txt"], client.sha(original))

    def test_changed_content_and_traversal_are_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            root, target = Path(name) / "source", Path(name) / "target"
            root.mkdir()
            target.mkdir()
            (root / "sample.txt").write_bytes(b"changed")
            (root / "SHA256SUMS").write_text(
                client.sha(b"original") + "  sample.txt\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "VERSION_MISMATCH"):
                client.copy_release(root, target)
            self.assertFalse((target / "sample.txt").exists())
        for value in ("../escape", "/absolute", "C:/absolute", "a\\b", ".git/config",
                      "data/private.csv", "MAG_Handoff/state/real.sqlite3"):
            with self.subTest(value=value), self.assertRaises(RuntimeError):
                client.safe_relative(value)

    def test_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "real.txt").write_bytes(b"content")
            try:
                (root / "link.txt").symlink_to(root / "real.txt")
            except OSError:
                self.skipTest("symlink creation unavailable on this maintainer machine")
            with self.assertRaisesRegex(RuntimeError, "Linked"):
                client.ordinary_file(root, client.safe_relative("link.txt"))

    def test_missing_runtime_is_blocked_without_installation(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            folder = root / "MAG_REAL/scripts"
            folder.mkdir(parents=True)
            (folder / "original.json").write_text('{"runtime/python.exe":"abc"}')
            (folder / "wheels.json").write_text("[]")
            before = sorted(str(path.relative_to(root)) for path in root.rglob("*"))
            with self.assertRaises(client.Blocked):
                client.installed_python(root)
            after = sorted(str(path.relative_to(root)) for path in root.rglob("*"))
            self.assertEqual(before, after)

    def test_existing_runtime_uses_canonical_manifest_signature(self):
        with tempfile.TemporaryDirectory() as name:
            root, canonical = Path(name) / "source", Path(name) / "canonical"
            for base in (root, canonical):
                (base / "MAG_REAL/scripts").mkdir(parents=True)
                (base / "MAG_REAL/scripts/original.json").write_text('{"runtime/python.exe":"abc"}')
            wheels = b"[\n]\n"
            (root / "MAG_REAL/scripts/wheels.json").write_bytes(wheels.replace(b"\n", b"\r\n"))
            (canonical / "MAG_REAL/scripts/wheels.json").write_bytes(wheels)
            expected = client.sha((client.sha(wheels) + json.dumps({"runtime/python.exe": "abc"}, sort_keys=True)).encode())
            environment = root / "MAG_REAL" / ("env313_" + expected[:16])
            environment.mkdir()
            (environment / "python.exe").write_bytes(b"not executed by this test")
            (environment / "READY").write_text(expected)
            executable, signature = client.installed_python(root, canonical)
            self.assertEqual(executable, environment / "python.exe")
            self.assertEqual(signature, expected)


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="q10-client-test-")
        state = Path(cls.temporary.name)
        cls.study = Study(state, read(ROOT / "checked/scope.json"), {"fixture": "client-contract"})
        cls.preflight = Preflight(ROOT, state, cls.study.plan)
        cls.full = FullInputs(ROOT, state, cls.study.plan)
        cls.study.full_inputs = cls.full
        cls.mode = "valid"
        cls.posts = []
        cls.session_token = "fixture-session-token-do-not-log"

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def send(self, value, status=200, kind="application/json"):
                payload = value if isinstance(value, bytes) else json.dumps(value).encode()
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self):
                if self.path == "/":
                    page = (ROOT / "MAG_Handoff/web/index.html").read_text(encoding="utf-8")
                    page = page.replace("__TOKEN__", cls.session_token)
                    page += (ROOT / "MAG_REAL/web/thesis.html").read_text(encoding="utf-8")
                    return self.send(page.encode(), kind="text/html")
                if self.path == "/thesis.js":
                    return self.send((ROOT / "MAG_REAL/web/thesis.js").read_bytes(), kind="text/javascript")
                if self.path == "/api/thesis":
                    status = dict(cls.study.snapshot(), audit=cls.preflight.snapshot(), full=cls.full.snapshot())
                    if cls.mode == "bad_state":
                        status["qualified"] = 1
                    return self.send(status)
                if self.path == "/api/thesis-methods":
                    methods = cls.study.rows[:-1] if cls.mode == "bad_count" else cls.study.rows
                    return self.send(methods)
                if self.path == "/api/thesis.zip":
                    return self.send(b"not a zip" if cls.mode == "bad_zip" else cls.study.export(),
                                     kind="application/zip")
                return self.send({"error": "unknown route"}, 404)

            def do_POST(self):
                origin = "http://127.0.0.1:" + str(self.server.server_port)
                if cls.mode == "auth_denied" or self.headers.get("Origin") != origin or self.headers.get("X-Mag") != cls.session_token:
                    return self.send({"error": "auth rejected, 122 and 538 are irrelevant"}, 403)
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                cls.posts.append(body)
                try:
                    result = cls.study.command(body)
                except Rejected as error:
                    return self.send({"error": str(error)}, 409)
                return self.send(result, 202)

        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.worker = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.worker.start()
        cls.url = "http://127.0.0.1:" + str(cls.server.server_port) + "/"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.worker.join(timeout=5)
        cls.study.close()
        cls.temporary.cleanup()

    def setUp(self):
        type(self).mode = "valid"
        type(self).posts = []

    def test_real_registry_export_and_authenticated_gate(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            payload = client.check_http(self.url)
        self.assertTrue(payload.startswith(b"PK"))
        self.assertEqual(self.posts, [{"action": "start", "id": ""}, {"action": "resume", "id": ""}])
        self.assertNotIn(self.session_token, output.getvalue())
        self.assertEqual(self.study.snapshot()["done"], 0)
        self.assertEqual(self.study.snapshot()["id"], "")
        self.assertEqual(self.preflight.snapshot()["state"], "IDLE")
        self.assertEqual(self.full.snapshot()["state"], "IDLE")

    def test_auth_failure_is_not_accepted_as_scientific_gate(self):
        type(self).mode = "auth_denied"
        with self.assertRaisesRegex(RuntimeError, "gate did not reject"):
            client.check_http(self.url)
        self.assertEqual(self.posts, [])

    def test_bad_state_and_count_fail_before_post(self):
        for mode in ("bad_state", "bad_count"):
            type(self).mode = mode
            with self.subTest(mode=mode), self.assertRaises(RuntimeError):
                client.check_http(self.url)
            self.assertEqual(self.posts, [])

    def test_corrupt_export_is_rejected(self):
        type(self).mode = "bad_zip"
        with self.assertRaises(client.zipfile.BadZipFile):
            client.check_http(self.url)

    def test_non_loopback_and_redirect_addresses_are_rejected(self):
        for url in ("https://127.0.0.1:99/", "http://example.com:99/", "http://127.0.0.1:99/?token=x",
                    "http://user:secret@127.0.0.1:99/"):
            with self.subTest(url=url), self.assertRaises(RuntimeError):
                client.loopback_url(url)


class ReceiptTests(unittest.TestCase):
    @unittest.skipIf(sys.platform == "win32", "non-Windows refusal is a Linux maintainer check")
    def test_packaging_failure_is_recorded_and_propagated(self):
        with tempfile.TemporaryDirectory() as name, contextlib.redirect_stdout(io.StringIO()):
            root = Path(name)
            with mock.patch.object(client.zipfile, "ZipFile", side_effect=OSError("injected disk failure")):
                self.assertEqual(client.main(root), 1)
            log = next((root / "logs").glob("*.log")).read_text(encoding="utf-8")
            self.assertIn("injected disk failure", log)
            self.assertIn("STATUS=FAIL EXIT=1", log)
            self.assertNotIn("SEND_ARCHIVE", log)
            self.assertEqual(list((root / "logs").glob("*.zip")), [])

    @unittest.skipIf(sys.platform == "win32", "non-Windows refusal is a Linux maintainer check")
    def test_non_windows_run_has_failure_receipt_and_does_not_overwrite_logs(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(client.main(root), 2)
                self.assertEqual(client.main(root), 2)
            logs = list((root / "logs").glob("*.log"))
            archives = list((root / "logs").glob("*.zip"))
            self.assertEqual(len(logs), 2)
            self.assertEqual(len(archives), 2)
            for archive in archives:
                with client.zipfile.ZipFile(archive) as item:
                    result = json.loads(item.read("result.json"))
                    self.assertEqual(result["status"], "BLOCKED")
                    self.assertEqual(result["exit"], 2)
                    self.assertIn(b"STATUS=BLOCKED EXIT=2", item.read("check.log"))


class LifecycleTests(unittest.TestCase):
    def test_owned_child_stops_after_http_check(self):
        with tempfile.TemporaryDirectory(prefix="q10-lifecycle-") as name:
            root = Path(name)
            folder = root / "MAG_REAL/scripts"
            folder.mkdir(parents=True)
            source = (
                "import sys\n"
                + "sys.path.insert(0, " + repr(str(ROOT / "scripts")) + ")\n"
                + "from check_q10_handoff_tests import HttpTests\n"
                + "HttpTests.setUpClass()\n"
                + "print('MAG_URL=' + HttpTests.url, flush=True)\n"
                + "sys.stdin.buffer.readline()\n"
                + "HttpTests.tearDownClass()\n"
            )
            (folder / "webapp.py").write_text(source, encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()) as output:
                audit = client.check_server(Path(sys.executable), root)
            self.assertTrue(audit.startswith(b"PK"))
            self.assertIn("isolated server stopped normally", output.getvalue())

    def test_child_startup_failure_is_not_reported_as_pass(self):
        with tempfile.TemporaryDirectory(prefix="q10-exit-") as name:
            root = Path(name)
            folder = root / "MAG_REAL/scripts"
            folder.mkdir(parents=True)
            (folder / "webapp.py").write_text("raise SystemExit(7)\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                client.check_server(Path(sys.executable), root)


if __name__ == "__main__":
    unittest.main(verbosity=2)
