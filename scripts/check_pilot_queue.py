"""Short real subprocess fixtures for the bounded calibration queue; no model training."""

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch


PROJECT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("pilot_queue_under_test", PROJECT / "scripts/pilot_queue.py")
queue = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(queue)


def fixture(arguments):
    path, result, stop = map(Path, arguments)
    job = json.loads(path.read_text(encoding="utf-8"))
    counter = Path(job["counter"])
    count = len(counter.read_text().splitlines()) if counter.exists() else 0
    with counter.open("a", encoding="utf-8") as stream:
        stream.write(job["id"] + "\n")
    print("FIXTURE_STDOUT", job["id"], flush=True)
    print("FIXTURE_STDERR", job["id"], file=sys.stderr, flush=True)
    behavior = job["behavior"]
    if behavior == "fail":
        return 7
    if behavior == "resource":
        return 137
    if behavior == "invalid_result":
        result.write_text('{"status":"PENDING"}', encoding="utf-8")
        return 0
    if behavior == "ignore_stop":
        while True:
            time.sleep(0.05)
    if behavior == "operator_once" and count == 0:
        Path(job["external_stop"]).write_text("stop", encoding="ascii")
        behavior = "cooperative"
    if behavior == "crash_once" and count == 0:
        while True:
            time.sleep(0.05)
    if behavior == "cooperative":
        while not stop.exists():
            time.sleep(0.01)
        return 130
    result.write_text(json.dumps({"status": "COMPLETE", "observations": {"measured": 3}}), encoding="utf-8")
    return 0


class PilotQueueChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="pilot_queue_fixture_", dir=PROJECT / "logs")
        self.root = Path(self.temporary.name)
        self.state = self.root / "state"
        self.plan_path = self.root / "plan.json"
        self.external_stop = self.root / "operator.stop"
        self.jobs = []

    def tearDown(self):
        self.temporary.cleanup()

    def job(self, name, behavior="success", timeout=3):
        worker_input = self.root / (name + ".json")
        worker_input.write_text(json.dumps(dict(id=name, behavior=behavior,
            counter=str(self.root / (name + ".count")), external_stop=str(self.external_stop))), encoding="utf-8")
        spec = dict(id=name, argv=[sys.executable, "-I", "-B", "-u", str(Path(__file__).resolve()),
            "--fixture", str(worker_input), "{result_file}", "{stop_file}"],
            cwd=str(self.root), timeout_seconds=timeout,
            inputs=[dict(path=str(worker_input), sha256=queue.file_sha(worker_input))])
        self.jobs.append(spec)
        return spec

    def write_plan(self):
        self.plan_path.write_text(json.dumps(dict(schema=1, purpose="CALIBRATION_ONLY", jobs=self.jobs)), encoding="utf-8")

    def run_part(self, **kwargs):
        self.write_plan()
        output = io.StringIO()
        with patch.object(queue, "ROOT", self.root), contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            code = queue.run_queue(self.plan_path, self.state, budget_seconds=kwargs.pop("budget_seconds", 8),
                                   grace_seconds=kwargs.pop("grace_seconds", 0.1),
                                   stop_file=self.external_stop, **kwargs)
        result = json.loads((self.state / "summary.json").read_text())
        progress = json.loads((self.state / "progress.json").read_text())
        self.assertEqual(result, progress)
        return code, result, output.getvalue()

    def count(self, name):
        path = self.root / (name + ".count")
        return len(path.read_text().splitlines()) if path.exists() else 0

    def test_complete_reuse_and_output_receipts(self):
        self.job("one"); self.job("two")
        code, result, output = self.run_part()
        self.assertEqual((code, result["state"], result["done"], result["total"]), (0, "ALL_COMPLETE", 2, 2))
        self.assertIn("FIXTURE_STDOUT one", output)
        self.assertIn("FIXTURE_STDERR two", output)
        self.assertFalse(result["admission_changed"])
        self.assertEqual(result["scientific_launch"], "BLOCKED")
        for attempt in result["attempts"]:
            self.assertEqual(attempt["status"], "COMPLETE")
            self.assertEqual(queue.file_sha(attempt["result_file"]), attempt["result_sha256"])
            self.assertEqual(queue.file_sha(attempt["log_file"]), attempt["log_sha256"])
        code, repeated, _ = self.run_part()
        self.assertEqual((code, repeated["state"], repeated["attempts"]), (0, "ALL_COMPLETE", []))
        self.assertEqual((self.count("one"), self.count("two")), (1, 1))
        self.assertEqual(len(list(self.state.glob("part_*.log"))), 2)

    def test_failure_is_not_complete_and_not_retried(self):
        self.job("bad", "fail"); self.job("invalid", "invalid_result"); self.job("ok")
        code, result, _ = self.run_part()
        self.assertEqual((code, result["state"], result["done"]), (1, "FAILED", 1))
        self.assertEqual(result["jobs"], {"bad": "FAILED", "invalid": "FAILED", "ok": "COMPLETE"})
        for attempt in result["attempts"][:2]:
            self.assertIsNone(attempt["result_file"])
        self.run_part()
        self.assertEqual((self.count("bad"), self.count("invalid"), self.count("ok")), (1, 1, 1))

    def test_job_timeout_once_per_part_and_resume(self):
        self.job("slow", "ignore_stop", timeout=0.5); self.job("ok")
        unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            code, result, _ = self.run_part()
            self.assertIsNone(unrelated.poll(), "queue terminated an unrelated process")
        finally:
            unrelated.terminate(); unrelated.wait(timeout=5)
        self.assertEqual((code, result["state"], result["jobs"]["slow"]), (0, "PART_COMPLETE", "TIMEOUT"))
        self.assertEqual(result["attempts"][0]["reason"], "JOB_BUDGET")
        self.assertTrue(result["attempts"][0]["forced_termination"])
        self.assertIsNone(result["attempts"][0]["result_file"])
        self.assertEqual((self.count("slow"), self.count("ok")), (1, 1))
        self.run_part()
        self.assertEqual((self.count("slow"), self.count("ok")), (2, 1))

    def test_part_budget_and_resource_status(self):
        self.job("slow", "ignore_stop", timeout=5); self.job("later")
        code, result, _ = self.run_part(budget_seconds=0.5)
        self.assertEqual((code, result["state"]), (0, "PART_COMPLETE"))
        self.assertEqual(result["attempts"][0]["reason"], "PART_BUDGET")
        self.assertEqual(result["attempts"][0]["status"], "TIMEOUT")
        self.assertEqual(self.count("later"), 0)
        other = self.root / "resource_state"
        self.jobs = []; self.job("memory", "resource"); self.job("after")
        self.state = other
        code, result, _ = self.run_part()
        self.assertEqual((code, result["state"], result["jobs"]["memory"]), (0, "PART_COMPLETE", "RESOURCE_LIMIT"))
        self.assertEqual(result["jobs"]["after"], "COMPLETE")
        self.assertIsNone(result["attempts"][0]["result_file"])

    def test_operator_stop_and_same_plan_resume(self):
        self.job("pause", "operator_once"); self.job("later")
        code, result, _ = self.run_part()
        self.assertEqual((code, result["state"], result["jobs"]["pause"]), (130, "INTERRUPTED", "INTERRUPTED"))
        self.assertFalse(result["attempts"][0]["forced_termination"])
        self.assertEqual(self.count("later"), 0)
        self.external_stop.unlink()
        code, resumed, _ = self.run_part()
        self.assertEqual((code, resumed["state"], resumed["done"]), (0, "ALL_COMPLETE", 2))
        self.assertEqual((self.count("pause"), self.count("later")), (2, 1))

    def test_changed_plan_inputs_and_completed_result(self):
        self.job("one")
        self.run_part()
        self.jobs[0]["timeout_seconds"] = 4
        code, result, _ = self.run_part()
        self.assertEqual(code, 2)
        self.assertIn("CHANGED_PLAN_OR_RECEIPT", result["error"])
        self.jobs[0]["timeout_seconds"] = 3
        receipt = next(self.state.glob("attempts/*/result.json"))
        original = receipt.read_bytes()
        receipt.write_text("corrupt", encoding="ascii")
        code, result, _ = self.run_part()
        self.assertEqual(code, 2)
        self.assertIn("COMPLETED_RESULT_CORRUPT", result["error"])
        receipt.write_bytes(original)
        (self.root / "one.json").write_text("{}", encoding="ascii")
        code, result, _ = self.run_part()
        self.assertEqual(code, 2)
        self.assertIn("CHANGED_INPUT", result["error"])
        self.assertEqual(self.count("one"), 1)

    def test_checkpoint_corruption_and_max_budget(self):
        self.job("one")
        code, result, _ = self.run_part(budget_seconds=43201)
        self.assertEqual(code, 2)
        self.assertEqual(self.count("one"), 0)
        self.run_part()
        with sqlite3.connect(self.state / "queue.sqlite") as db:
            db.execute("update receipts set sha256='corrupt' where name like 'attempt_finish:%'")
        code, result, _ = self.run_part()
        self.assertEqual(code, 2)
        self.assertIn("CHECKPOINT_CORRUPT", result["error"])
        self.assertEqual(self.count("one"), 1)

    def test_parent_pipe_eof_interrupts_owned_worker(self):
        self.job("cooperate", "cooperative", timeout=5)
        # A real CLI invocation uses the real project root, and all fixture paths are inside it.
        self.write_plan()
        output = self.root / "watch.log"
        with output.open("wb") as stream:
            process = subprocess.Popen([sys.executable, "-I", "-B", "-u", str(PROJECT / "scripts/pilot_queue.py"),
                "--plan", str(self.plan_path), "--state", str(self.state), "--budget-seconds", "8",
                "--grace-seconds", "0.2", "--watch-stdin"], stdin=subprocess.PIPE, stdout=stream, stderr=subprocess.STDOUT)
            try:
                end = time.monotonic() + 3
                while not (self.root / "cooperate.count").exists() and time.monotonic() < end:
                    time.sleep(0.02)
                self.assertTrue((self.root / "cooperate.count").exists(), "worker did not start")
                process.stdin.close()
                self.assertEqual(process.wait(timeout=3), 130)
            finally:
                if process.poll() is None:
                    process.kill(); process.wait(timeout=3)
                if not process.stdin.closed:
                    process.stdin.close()
        result = json.loads((self.state / "summary.json").read_text())
        self.assertEqual(result["state"], "INTERRUPTED")
        self.assertEqual(result["attempts"][0]["reason"], "PARENT_STDIN_EOF")
        self.assertFalse(result["attempts"][0]["forced_termination"])

    @unittest.skipUnless(os.name == "nt" or sys.platform.startswith("linux"), "parent-death scope is Windows/Linux")
    def test_queue_crash_recovery_preserves_complete_jobs(self):
        self.job("complete"); self.job("interrupted", "crash_once", timeout=6)
        self.write_plan()
        command = [sys.executable, "-I", "-B", "-u", str(PROJECT / "scripts/pilot_queue.py"),
                   "--plan", str(self.plan_path), "--state", str(self.state),
                   "--budget-seconds", "8", "--grace-seconds", "0.1"]
        with (self.root / "crash.log").open("wb") as output:
            process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
            try:
                end = time.monotonic() + 4
                while not (self.root / "interrupted.count").exists() and time.monotonic() < end:
                    time.sleep(0.02)
                self.assertTrue((self.root / "interrupted.count").exists())
                process.kill(); process.wait(timeout=3)
            finally:
                if process.poll() is None:
                    process.kill(); process.wait(timeout=3)
        # Allow the OS to deliver the close-job/parent-death termination.
        time.sleep(0.05)
        resumed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 timeout=5, text=True, encoding="utf-8")
        self.assertEqual(resumed.returncode, 0, resumed.stdout)
        summary = json.loads((self.state / "summary.json").read_text())
        self.assertEqual((summary["state"], summary["done"]), ("ALL_COMPLETE", 2))
        self.assertEqual((self.count("complete"), self.count("interrupted")), (1, 2))
        with sqlite3.connect(self.state / "queue.sqlite") as db:
            rows = [json.loads(r[0]) for r in db.execute(
                "select payload from receipts where name like 'attempt_finish:%'")]
        recovered = [r for r in rows if r.get("reason") == "RECOVERED_UNFINISHED_ATTEMPT"]
        self.assertEqual(len(recovered), 1)
        self.assertIsNone(recovered[0]["elapsed_seconds"])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--fixture":
        raise SystemExit(fixture(sys.argv[2:]))
    print("PURPOSE: bounded pilot queue subprocess controls; no scientific series", flush=True)
    print("PLATFORM:", sys.platform, "; native Windows JobObject checks require Windows", flush=True)
    unittest.main(verbosity=2)
