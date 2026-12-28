"""Focused regression for the native pilot's WinError 5 / cp1252 failure.

Inject the observed Windows exceptions into real short subprocess fixtures.
No recommendation model, dataset or scientific admission is changed or run.
These controls do not substitute for the student's native Windows acceptance.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
import unittest
from unittest.mock import patch


PROJECT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("pilot_queue_windows_io", PROJECT / "scripts/pilot_queue.py")
queue = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(queue)


def windows_lock(source, target, code=5):
    error = PermissionError(13, "Отказано в доступе", str(source), str(target))
    error.winerror = code
    return error


def fixture(arguments):
    name, counter, result, _stop = arguments
    with Path(counter).open("a", encoding="utf-8") as stream:
        stream.write(name + "\n")
    print("FIXTURE_STARTED " + name, flush=True)
    print("Диагностика Windows", flush=True)
    time.sleep(0.35)
    Path(result).write_text(json.dumps({"status": "COMPLETE", "fixture": name}), encoding="utf-8")
    return 0


class WindowsIOChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="pilot_windows_io_", dir=PROJECT / "logs")
        self.root = Path(self.temporary.name)
        self.state = self.root / "queue"
        self.plan_path = self.root / "plan.json"
        self.real_replace = queue.os.replace

    def tearDown(self):
        self.temporary.cleanup()

    def plan(self):
        worker = Path(__file__).resolve()
        jobs = [dict(id=name, cwd=str(self.root), timeout_seconds=5,
            argv=[sys.executable, "-I", "-X", "utf8", "-B", "-u", str(worker), "--fixture", name,
                  str(self.root / (name + ".count")), "{result_file}", "{stop_file}"],
            inputs=[dict(path=str(worker), sha256=queue.file_sha(worker))]) for name in ("one", "two", "three")]
        plan = dict(schema=1, purpose="CALIBRATION_ONLY", jobs=jobs)
        self.plan_path.write_text(json.dumps(plan), encoding="utf-8")
        return plan

    def historical_binding(self, db_path, **changes):
        """Prepare a valid old-version fixture, never alter production receipts."""
        with sqlite3.connect(db_path) as db:
            previous = json.loads(db.execute("select payload from receipts where name='plan'").fetchone()[0])
            previous.update(queue_sha256=queue.WINDOWS_IO_COMPAT_FROM_SHA256, **changes)
            payload, sha = queue.encode(previous), queue.digest(previous)
            db.execute("update receipts set payload=?,sha256=? where name='plan'", (payload, sha))
        return payload, sha

    def run_part(self, replacement):
        output = io.BytesIO()
        console = io.TextIOWrapper(output, encoding="cp1252", errors="strict", write_through=True)
        # A fixture plan may reference this script, while its work products stay
        # in the temporary directory inside the project.
        with patch.object(queue.os, "replace", side_effect=replacement), \
                contextlib.redirect_stdout(console), contextlib.redirect_stderr(console):
            code = queue.run_queue(self.plan_path, self.state, budget_seconds=10, grace_seconds=0.1)
        console.flush()
        console_text = output.getvalue().decode("cp1252")
        console.detach()
        summary = json.loads((self.state / "summary.json").read_text(encoding="utf-8"))
        return code, summary, console_text

    def test_transient_windows_replace_retains_complete_snapshot(self):
        target = self.root / "progress.json"
        old, new = {"state": "RUNNING", "done": 2}, {"state": "RUNNING", "done": 3}
        for winerror in (5, 32, 33):
            queue.atomic_json(target, old)
            calls = []

            def replacement(source, destination):
                calls.append((source, destination))
                self.assertEqual(json.loads(target.read_text()), old)
                self.assertEqual(json.loads(Path(source).read_text()), new)
                if len(calls) < 3:
                    raise windows_lock(source, destination, winerror)
                return self.real_replace(source, destination)

            with self.subTest(winerror=winerror), patch.object(queue.os, "replace", side_effect=replacement), \
                    patch.object(queue.time, "sleep") as sleep:
                queue.atomic_json(target, new)
                self.assertEqual(len(calls), 3)
                self.assertEqual([call.args[0] for call in sleep.call_args_list], [0.01, 0.02])
            self.assertEqual(json.loads(target.read_text()), new)
            self.assertEqual(list(self.root.glob("*.tmp.*")), [])

    def test_persistent_or_unrelated_io_errors_fail_closed(self):
        target = self.root / "progress.json"
        queue.atomic_json(target, {"done": 2})
        for code, expected_calls in ((5, len(queue.WINDOWS_REPLACE_RETRY_DELAYS) + 1), (112, 1), (None, 1)):
            calls = []

            def replacement(source, destination):
                calls.append((source, destination))
                error = windows_lock(source, destination, code)
                if code is None:
                    del error.winerror
                raise error

            with self.subTest(winerror=code), patch.object(queue.os, "replace", side_effect=replacement), \
                    patch.object(queue.time, "sleep") as sleep:
                with self.assertRaises(PermissionError):
                    queue.atomic_json(target, {"done": 3})
                self.assertEqual(len(calls), expected_calls)
                self.assertEqual(sleep.call_count, expected_calls - 1)
            self.assertEqual(json.loads(target.read_text()), {"done": 2})
            self.assertEqual(list(self.root.glob("*.tmp.*")), [])

    def test_error_text_is_preserved_in_utf8_log_and_cp1252_console(self):
        raw = io.BytesIO()
        console = io.TextIOWrapper(raw, encoding="cp1252", errors="strict", write_through=True)
        log = io.StringIO()
        text = "PermissionError: [WinError 5] Отказано в доступе\n"
        tee = queue.Tee(console, log)
        self.assertEqual(tee.write(text), len(text))
        self.assertEqual(log.getvalue(), text)
        self.assertIn("\\u041e", raw.getvalue().decode("cp1252"))
        console.detach()

    def test_real_queue_survives_third_job_progress_lock(self):
        self.plan()
        injected = []

        def replacement(source, destination):
            if Path(destination).name == "progress.json":
                body = json.loads(Path(source).read_text(encoding="utf-8"))
                if body.get("active") == "three" and len(body.get("attempts", [])) == 2 and len(injected) < 2:
                    injected.append(body["done"])
                    raise windows_lock(source, destination)
            return self.real_replace(source, destination)

        code, result, console = self.run_part(replacement)
        self.assertEqual(injected, [2, 2])
        self.assertEqual((code, result["status"], result["done"]), (0, "ALL_COMPLETE", 3))
        self.assertEqual([a["status"] for a in result["attempts"]], ["COMPLETE"] * 3)
        self.assertIn("\\u0414", console)
        self.assertIn("Диагностика Windows", Path(result["log_file"]).read_text(encoding="utf-8"))
        self.assertFalse(result["admission_changed"])

    def test_persistent_third_job_lock_saves_error_and_resumes_two_completed_jobs(self):
        self.plan()
        injected = []

        def replacement(source, destination):
            if Path(destination).name == "progress.json":
                body = json.loads(Path(source).read_text(encoding="utf-8"))
                logs = self.state.glob("attempts/*/worker.log")
                third_started = any("FIXTURE_STARTED three" in path.read_text(encoding="utf-8") for path in logs)
                # Once the observed third-job race starts, keep the target
                # locked through finalization as well as the live snapshot.
                if injected or (body.get("active") == "three" and third_started):
                    injected.append(body["done"])
                    raise windows_lock(source, destination)
            return self.real_replace(source, destination)

        code, failed, console = self.run_part(replacement)
        self.assertEqual(len(injected), 2 * (len(queue.WINDOWS_REPLACE_RETRY_DELAYS) + 1))
        self.assertEqual((code, failed["status"], failed["done"]), (2, "BLOCKED", 2))
        self.assertEqual(failed["exit"], code)
        self.assertIn("Отказано в доступе", failed["progress_snapshot_error"])
        self.assertIn("Отказано в доступе", failed["error"])
        self.assertIn("ERROR: PermissionError", console)
        self.assertIn("Отказано в доступе", Path(failed["log_file"]).read_text(encoding="utf-8"))
        first_hashes = [a["result_sha256"] for a in failed["attempts"]]
        # This is an I/O recovery control on the current queue. An EASE code
        # transition needs the specific released pilot inputs and an existing
        # old I/O receipt; this generic worker must not pretend to have them.
        with sqlite3.connect(self.state / "queue.sqlite") as db:
            original_binding = db.execute("select payload,sha256 from receipts where name='plan'").fetchone()
        code, resumed, _ = self.run_part(self.real_replace)
        self.assertEqual((code, resumed["status"], resumed["done"]), (0, "ALL_COMPLETE", 3))
        self.assertEqual([a["job_id"] for a in resumed["attempts"]], ["three"])
        self.assertEqual([(self.root / (name + ".count")).read_text().splitlines() for name in ("one", "two")],
                         [["one"], ["two"]])
        self.assertEqual((self.root / "three.count").read_text().splitlines(), ["three", "three"])
        self.assertEqual([queue.file_sha(a["result_file"]) for a in failed["attempts"]], first_hashes)
        store = queue.Store(self.state / "queue.sqlite", queue.load_plan(self.plan_path))
        try:
            recovered = [a for a in store.list("attempt_finish:") if a.get("reason") == "RECOVERED_UNFINISHED_ATTEMPT"]
            self.assertEqual(len(recovered), 1)
            self.assertEqual(recovered[0]["elapsed_status"], "UNKNOWN_AFTER_PROCESS_LOSS")
            self.assertIsNone(recovered[0]["elapsed_seconds"])
            recovered_start = store.get("attempt_start:" + recovered[0]["attempt_id"])
            self.assertEqual(recovered[0]["execution"], recovered_start["execution"])
            self.assertEqual(store.db.execute("select payload,sha256 from receipts where name='plan'").fetchone(),
                             original_binding)
            self.assertEqual(store.list("queue_io_compat/"), [])
            self.assertEqual(store.list("queue_code_compat/"), [])
        finally:
            store.close()
        code, repeated, _ = self.run_part(self.real_replace)
        self.assertEqual((code, repeated["status"], repeated["done"], repeated["attempts"]),
                         (0, "ALL_COMPLETE", 3, []))
        with sqlite3.connect(self.state / "queue.sqlite") as db:
            self.assertEqual(db.execute("select count(*) from receipts where name like 'queue_io_compat/%'").fetchone()[0], 0)

    def test_existing_plan_rejects_changed_evidence(self):
        errors = {"old_code": "CODE_COMPATIBILITY_ORIGIN_NOT_APPROVED",
                  "new_code": "CODE_COMPATIBILITY_NOT_APPROVED",
                  "root": "CHANGED_PLAN_OR_RECEIPT:plan",
                  "plan": "CHANGED_PLAN_OR_RECEIPT:plan",
                  "plan_number_type": "CHANGED_PLAN_OR_RECEIPT:plan",
                  "input": "CHANGED_INPUT:", "result": "COMPLETED_RESULT_CORRUPT",
                  "receipt": "CHECKPOINT_CORRUPT"}
        for case in ("unchanged", *errors):
            with self.subTest(case=case):
                folder = self.root / case
                folder.mkdir()
                plan = self.plan()
                pinned = folder / "input.txt"
                pinned.write_text("approved fixture", encoding="utf-8")
                plan["jobs"][0]["inputs"].append(dict(path=str(pinned), sha256=queue.file_sha(pinned)))
                db_path = folder / "queue.sqlite"
                result = folder / "result.json"
                result.write_text('{"status":"COMPLETE"}', encoding="utf-8")
                store = queue.Store(db_path, plan)
                store.put("attempt_start:one", dict(attempt_id="one", job_id="one", sequence=0))
                store.put("attempt_finish:one", dict(attempt_id="one", job_id="one", status="COMPLETE",
                          result_file=str(result), result_sha256=queue.file_sha(result)))
                store.close()
                copied_code = folder / "pilot_queue.py"
                copied_code.write_bytes(Path(queue.__file__).read_bytes())
                for policy_name in ("pilot_queue_compat.json", "pilot_code_compat.json"):
                    (folder / policy_name).write_bytes(Path(queue.__file__).with_name(policy_name).read_bytes())
                if case in ("old_code", "root"):
                    with sqlite3.connect(db_path) as db:
                        previous = json.loads(db.execute("select payload from receipts where name='plan'").fetchone()[0])
                        previous["queue_sha256" if case == "old_code" else "root"] = "0" * 64
                        db.execute("update receipts set payload=?,sha256=? where name='plan'",
                                   (queue.encode(previous), queue.digest(previous)))
                elif case == "new_code":
                    with copied_code.open("ab") as stream:
                        stream.write(b"\n# unapproved revision\n")
                elif case == "plan":
                    plan["jobs"][0]["timeout_seconds"] = 4
                elif case == "plan_number_type":
                    # Equal Python values are not an equal canonical plan hash.
                    plan["jobs"][0]["timeout_seconds"] = 5.0
                elif case == "input":
                    pinned.write_text("changed fixture", encoding="utf-8")
                elif case == "result":
                    result.write_text('{"status":"COMPLETE","changed":true}', encoding="utf-8")
                elif case == "receipt":
                    with sqlite3.connect(db_path) as db:
                        db.execute("update receipts set sha256=? where name='attempt_finish:one'", ("0" * 64,))
                with patch.object(queue, "__file__", str(copied_code)):
                    if case == "unchanged":
                        store = queue.Store(db_path, plan)
                        try:
                            self.assertEqual(queue.states_from_store(store, plan)["one"], "COMPLETE")
                        finally:
                            store.close()
                    else:
                        with self.assertRaisesRegex(queue.Blocked, errors[case]):
                            store = queue.Store(db_path, plan)
                            try:
                                queue.states_from_store(store, plan)
                            finally:
                                store.close()
                with sqlite3.connect(db_path) as db:
                    self.assertEqual(db.execute("select count(*) from receipts where name like 'queue_io_compat/%'").fetchone()[0], 0)
                    self.assertEqual(db.execute("select count(*) from receipts where name like 'queue_code_compat/%'").fetchone()[0], 0)

    def test_original_queue_without_prior_io_receipt_cannot_skip_transition(self):
        plan = self.plan()
        self.state.mkdir()
        db_path = self.state / "queue.sqlite"
        store = queue.Store(db_path, plan)
        store.close()
        original_binding = self.historical_binding(db_path)
        with self.assertRaisesRegex(queue.Blocked, "PREVIOUS_IO_COMPATIBILITY_MISSING_OR_CHANGED"):
            queue.Store(db_path, plan)
        with sqlite3.connect(db_path) as db:
            self.assertEqual(db.execute("select payload,sha256 from receipts where name='plan'").fetchone(),
                             original_binding)
            self.assertEqual(db.execute("select count(*) from receipts where name like 'queue_%compat/%'").fetchone()[0], 0)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--fixture":
        raise SystemExit(fixture(sys.argv[2:]))
    unittest.main(verbosity=2)
