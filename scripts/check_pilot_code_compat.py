"""Focused synthetic controls for the exact EASE layout/queue transition.

No uploaded pilot database, original result, or real training dataset is edited.
"""
from __future__ import annotations

import contextlib
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
import pilot_queue as queue


def fixture_worker(arguments):
    config_path, result_path, _stop = map(Path, arguments)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    root = Path(config["root"])
    with Path(config["counter"]).open("a", encoding="utf-8") as stream:
        stream.write("new\n")
    result = dict(status="COMPLETE", fixture=True,
        implementation_sha256=queue.file_sha(root / queue.PILOT_WORKER_PATH),
        ranking_core_sha256=queue.file_sha(root / queue.RANKING_CORE_PATH))
    if config["mode"] == "wrong_result_code":
        result["ranking_core_sha256"] = queue.EASE_LAYOUT_FROM_SHA256
    result_path.write_text(json.dumps(result), encoding="utf-8")
    print("SYNTHETIC_FIXTURE_COMPLETE", config_path.stem, flush=True)
    return 0


def put_row(db, name, value):
    db.execute("insert or replace into receipts values(?,?,?)", (name, queue.encode(value), queue.digest(value)))


def rows(path):
    with sqlite3.connect(path) as db:
        return {name: (payload, sha) for name, payload, sha in db.execute("select name,payload,sha256 from receipts")}


@contextlib.contextmanager
def fixture(*, origin=queue.WINDOWS_IO_COMPAT_FROM_SHA256, completed=37, total=40,
            include_io=True, mode="valid"):
    with tempfile.TemporaryDirectory(prefix="pilot_code_compat_", dir=PROJECT / "logs") as folder:
        root = Path(folder)
        for relative in ("scripts/pilot_queue.py", "scripts/pilot_queue_compat.json", "scripts/pilot_code_compat.json",
                         queue.PILOT_WORKER_PATH, queue.RANKING_CORE_PATH):
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((PROJECT / relative).read_bytes())
        source = root / "source.txt"
        source.write_text("unchanged synthetic train input\n", encoding="utf-8")
        state = root / "state"
        state.mkdir()
        jobs, counters, result_paths = [], [], []
        core_pin = queue.EASE_LAYOUT_TO_SHA256 if origin is None else queue.EASE_LAYOUT_FROM_SHA256
        for index in range(total):
            name = "job" + str(index).zfill(2)
            counter = root / (name + ".count")
            counters.append(counter)
            if origin is not None:
                counter.write_text("old\n", encoding="utf-8")
            config = root / (name + ".json")
            config.write_text(json.dumps(dict(root=str(root), counter=str(counter), mode=mode)), encoding="utf-8")
            jobs.append(dict(id=name, cwd=".", timeout_seconds=5,
                argv=[sys.executable, "-I", "-X", "utf8", "-B", "-u", str(Path(__file__).resolve()),
                      "--fixture", str(config), "{result_file}", "{stop_file}"],
                inputs=[dict(path=queue.PILOT_WORKER_PATH, sha256=queue.PILOT_WORKER_SHA256),
                        dict(path=queue.RANKING_CORE_PATH, sha256=core_pin),
                        dict(path="source.txt", sha256=queue.file_sha(source)),
                        dict(path=config.name, sha256=queue.file_sha(config))]))
        plan = dict(schema=1, purpose="CALIBRATION_ONLY", jobs=jobs)
        plan_path = root / "plan.json"
        plan_path.write_text(json.dumps(plan), encoding="utf-8")
        db_path = state / "queue.sqlite"
        original_rows = {}
        if origin is not None:
            original = dict(plan=plan, root=str(root.resolve()), queue_sha256=origin)
            with sqlite3.connect(db_path) as db:
                db.execute("create table receipts(name text primary key,payload text,sha256 text)")
                put_row(db, "plan", original)
                if origin == queue.WINDOWS_IO_COMPAT_FROM_SHA256 and include_io:
                    name = "queue_io_compat/" + origin + "/" + queue.WINDOWS_IO_COMPAT_TO_SHA256
                    put_row(db, name, dict(schema=1, purpose="WINDOWS_PILOT_ATOMIC_IO_FIX",
                        from_queue_sha256=origin, to_queue_sha256=queue.WINDOWS_IO_COMPAT_TO_SHA256,
                        plan_sha256=queue.digest(plan), original_plan_receipt_sha256=queue.digest(original),
                        compatibility_file_sha256=queue.WINDOWS_IO_POLICY_SHA256))
                for index, job in enumerate(jobs):
                    identifier = "old_" + job["id"]
                    put_row(db, "attempt_start:" + identifier, dict(attempt_id=identifier, job_id=job["id"],
                        sequence=index, part_id="historical", job_sha256=queue.digest(job), log_file="fixture"))
                    result_path = root / (identifier + "_result.json")
                    finish = dict(attempt_id=identifier, job_id=job["id"], part_id="historical",
                                  status="TIMEOUT", result_file=None, result_sha256=None)
                    if index < completed:
                        result_path.write_text(json.dumps(dict(status="COMPLETE", fixture=True,
                            implementation_sha256=queue.PILOT_WORKER_SHA256,
                            ranking_core_sha256=queue.EASE_LAYOUT_FROM_SHA256)), encoding="utf-8")
                        result_paths.append(result_path)
                        finish.update(status="COMPLETE", result_file=str(result_path), result_sha256=queue.file_sha(result_path))
                    put_row(db, "attempt_finish:" + identifier, finish)
            original_rows = rows(db_path)
        subject = SimpleNamespace(root=root, state=state, db=db_path, plan=plan, plan_path=plan_path,
            original_rows=original_rows, counters=counters, results=result_paths,
            plan_bytes=plan_path.read_bytes(), result_bytes={str(path): path.read_bytes() for path in result_paths})
        with patch.object(queue, "ROOT", root), patch.object(queue, "__file__", str(root / "scripts/pilot_queue.py")):
            yield subject


def run_part(subject):
    output = io.StringIO()
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
        code = queue.run_queue(subject.plan_path, subject.state, budget_seconds=10800, grace_seconds=0.1)
    return code, json.loads((subject.state / "summary.json").read_text(encoding="utf-8")), output.getvalue()


def edit_receipt(subject, name, update):
    with sqlite3.connect(subject.db) as db:
        body = json.loads(db.execute("select payload from receipts where name=?", (name,)).fetchone()[0])
        update(body)
        put_row(db, name, body)


class CodeCompatibilityChecks(unittest.TestCase):
    def test_exact_origins_keep_37_complete_and_resume_only_three(self):
        for origin in (queue.WINDOWS_IO_COMPAT_FROM_SHA256, queue.WINDOWS_IO_COMPAT_TO_SHA256):
            with self.subTest(origin=origin), fixture(origin=origin) as subject:
                code, summary, _ = run_part(subject)
                self.assertEqual((code, summary["status"], summary["done"], summary["total"]), (0, "ALL_COMPLETE", 40, 40))
                self.assertEqual(summary["budget_seconds"], 10800)
                self.assertEqual([attempt["job_id"] for attempt in summary["attempts"]], ["job37", "job38", "job39"])
                self.assertEqual(subject.plan_path.read_bytes(), subject.plan_bytes)
                for path, content in subject.result_bytes.items():
                    self.assertEqual(Path(path).read_bytes(), content)
                current = rows(subject.db)
                for name, row in subject.original_rows.items():
                    self.assertEqual(current[name], row)
                transitions = [name for name in current if name.startswith("queue_code_compat/")]
                self.assertEqual(len(transitions), 1)
                receipt = json.loads(current[transitions[0]][0])
                self.assertEqual(receipt["input_change"], queue.layout_input_change())
                self.assertEqual(receipt["previous_io_receipt"] is None, origin == queue.WINDOWS_IO_COMPAT_TO_SHA256)
                self.assertEqual(summary["execution"]["effective_code_sha256"][queue.RANKING_CORE_PATH], queue.EASE_LAYOUT_TO_SHA256)
                for attempt in summary["attempts"]:
                    self.assertEqual(attempt["execution"]["compatibility_receipt"]["sha256"], queue.digest(receipt))
                    pins = {item["path"]: item["sha256"] for item in attempt["execution"]["effective_inputs"]}
                    self.assertEqual(pins[queue.PILOT_WORKER_PATH], queue.PILOT_WORKER_SHA256)
                    self.assertEqual(pins[queue.RANKING_CORE_PATH], queue.EASE_LAYOUT_TO_SHA256)
                    result = json.loads(Path(attempt["result_file"]).read_text(encoding="utf-8"))
                    self.assertEqual(result["ranking_core_sha256"], queue.EASE_LAYOUT_TO_SHA256)
                self.assertEqual([path.read_text().splitlines() for path in subject.counters[:37]], [["old"]] * 37)
                self.assertEqual([path.read_text().splitlines() for path in subject.counters[37:]], [["old", "new"]] * 3)
                code, repeated, _ = run_part(subject)
                self.assertEqual((code, repeated["status"], repeated["done"], repeated["attempts"]), (0, "ALL_COMPLETE", 40, []))
                self.assertEqual([name for name in rows(subject.db) if name.startswith("queue_code_compat/")], transitions)

    def test_fresh_current_plan_needs_no_transition(self):
        with fixture(origin=None, completed=0, total=2) as subject:
            code, summary, _ = run_part(subject)
            self.assertEqual((code, summary["done"], summary["status"]), (0, 2, "ALL_COMPLETE"))
            self.assertIsNone(summary["execution"]["compatibility_receipt"])
            self.assertEqual(summary["execution"]["input_changes"], [])
            self.assertFalse(any(name.startswith("queue_code_compat/") for name in rows(subject.db)))
            code, repeated, _ = run_part(subject)
            self.assertEqual((code, repeated["attempts"]), (0, []))

    def test_default_input_check_remains_strict(self):
        with fixture() as subject:
            with self.assertRaisesRegex(queue.Blocked, "CHANGED_INPUT"):
                queue.check_inputs(subject.plan["jobs"][0])
            with self.assertRaisesRegex(queue.Blocked, "INPUT_COMPATIBILITY_NOT_APPROVED"):
                queue.check_inputs(subject.plan["jobs"][0], [dict(path="source.txt", from_sha256="0" * 64, to_sha256="1" * 64)])

    def test_unapproved_or_changed_evidence_is_blocked_before_new_attempt(self):
        cases = ("missing_io", "io_receipt", "io_policy", "policy_from", "policy_target", "policy_core", "policy_extra",
                 "queue_bytes", "original_queue", "root", "plan_number_type", "worker", "core", "source",
                 "recipe", "result", "old_result_code", "receipt", "old_plan_core_pin")
        for case in cases:
            with self.subTest(case=case), fixture(include_io=case != "missing_io") as subject:
                policy_path = subject.root / "scripts/pilot_code_compat.json"
                if case.startswith("policy_"):
                    policy = json.loads(policy_path.read_text())
                    if case == "policy_from":
                        policy["from_queue_sha256"] = "0" * 64
                    elif case == "policy_target":
                        policy["to_queue_sha256"] = "0" * 64
                    elif case == "policy_core":
                        policy["input_change"]["to_sha256"] = "0" * 64
                    else:
                        policy["extra"] = True
                    policy_path.write_text(json.dumps(policy), encoding="utf-8")
                elif case == "io_receipt":
                    name = next(name for name in subject.original_rows if name.startswith("queue_io_compat/"))
                    edit_receipt(subject, name, lambda body: body.update(original_plan_receipt_sha256="0" * 64))
                elif case in ("io_policy", "queue_bytes", "worker", "core", "source", "recipe"):
                    relative = {"io_policy": "scripts/pilot_queue_compat.json", "queue_bytes": "scripts/pilot_queue.py",
                        "worker": queue.PILOT_WORKER_PATH, "core": queue.RANKING_CORE_PATH,
                        "source": "source.txt", "recipe": "job00.json"}[case]
                    with (subject.root / relative).open("ab") as stream:
                        stream.write(b"\n ")
                elif case in ("original_queue", "root"):
                    edit_receipt(subject, "plan", lambda body: body.update(
                        {"queue_sha256" if case == "original_queue" else "root": "0" * 64}))
                elif case in ("plan_number_type", "old_plan_core_pin"):
                    if case == "plan_number_type":
                        subject.plan["jobs"][0]["timeout_seconds"] = 5.0
                    else:
                        subject.plan["jobs"][0]["inputs"][1]["sha256"] = "0" * 64
                    subject.plan_path.write_text(json.dumps(subject.plan), encoding="utf-8")
                elif case in ("result", "old_result_code"):
                    result_path = subject.results[0]
                    body = json.loads(result_path.read_text())
                    body["ranking_core_sha256"] = "0" * 64
                    result_path.write_text(json.dumps(body), encoding="utf-8")
                    if case == "old_result_code":
                        edit_receipt(subject, "attempt_finish:old_job00", lambda body: body.update(result_sha256=queue.file_sha(result_path)))
                elif case == "receipt":
                    with sqlite3.connect(subject.db) as db:
                        db.execute("update receipts set sha256=? where name='attempt_finish:old_job00'", ("0" * 64,))
                code, summary, _ = run_part(subject)
                self.assertEqual((code, summary["status"], summary["attempts"]), (2, "BLOCKED", []), case)
                self.assertFalse(any(name.startswith("queue_code_compat/") for name in rows(subject.db)), case)
                self.assertEqual([path.read_text().splitlines() for path in subject.counters], [["old"]] * 40)

    def test_successful_worker_with_wrong_core_hash_is_not_complete(self):
        with fixture(mode="wrong_result_code") as subject:
            code, summary, console = run_part(subject)
            self.assertEqual((code, summary["status"], summary["done"]), (1, "FAILED", 37))
            self.assertEqual([attempt["status"] for attempt in summary["attempts"]], ["FAILED"] * 3)
            self.assertIn("COMPLETE_RESULT_CODE_MISMATCH", console)

    def test_new_attempt_provenance_cannot_disagree_with_plan(self):
        with fixture() as subject:
            code, summary, _ = run_part(subject)
            self.assertEqual(code, 0)
            identifier = summary["attempts"][0]["attempt_id"]
            def change(body):
                body["execution"]["effective_inputs"][2]["sha256"] = "0" * 64
            edit_receipt(subject, "attempt_start:" + identifier, change)
            edit_receipt(subject, "attempt_finish:" + identifier, change)
            code, blocked, _ = run_part(subject)
            self.assertEqual((code, blocked["status"], blocked["attempts"]), (2, "BLOCKED", []))
            self.assertIn("ATTEMPT_INPUT_BINDING_CHANGED", blocked["error"])

    def test_existing_transition_rejects_changed_policy_bytes(self):
        with fixture() as subject:
            self.assertEqual(run_part(subject)[0], 0)
            with (subject.root / "scripts/pilot_code_compat.json").open("ab") as stream:
                stream.write(b"\n")
            code, summary, _ = run_part(subject)
            self.assertEqual((code, summary["status"], summary["attempts"]), (2, "BLOCKED", []))
            self.assertIn("CHANGED_PLAN_OR_RECEIPT:queue_code_compat/", summary["error"])


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--fixture":
        return fixture_worker(sys.argv[2:])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    log_path = PROJECT / "logs" / ("pilot_code_compat_controls_" + stamp + ".log")
    log_path.parent.mkdir(exist_ok=True)
    with log_path.open("x", encoding="utf-8") as log:
        with contextlib.redirect_stdout(queue.Tee(sys.stdout, log)), contextlib.redirect_stderr(queue.Tee(sys.stderr, log)):
            print("PURPOSE: exact EASE layout code compatibility; synthetic fixtures only")
            print("START_UTC:", queue.now())
            print("LOG:", log_path.relative_to(PROJECT))
            suite = unittest.defaultTestLoader.loadTestsFromTestCase(CodeCompatibilityChecks)
            result = unittest.TextTestRunner(verbosity=2).run(suite)
            status = 0 if result.wasSuccessful() else 1
            print("FINISH_UTC:", queue.now(), "STATUS:", "PASS" if status == 0 else "FAIL", "EXIT:", status)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
