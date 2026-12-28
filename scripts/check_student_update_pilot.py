#!/usr/bin/env python3
"""Focused local-Git fixtures for the student's update/start guard; no network or MAG launch."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("student_update_under_test", PROJECT / "scripts/student_update_pilot.py")
update = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(update)


def git(root, *args):
    return subprocess.run(["git", *args], cwd=root, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", check=True).stdout.strip()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))


class StudentUpdateChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="student_update_fixture_", dir=PROJECT / "logs")
        self.area = Path(self.temporary.name)
        self.source, self.remote, self.root = (self.area / name for name in ("source", "remote.git", "student"))
        self.source.mkdir()
        git(self.source, "init", "-b", "main")
        git(self.source, "config", "user.name", "MAG fixture")
        git(self.source, "config", "user.email", "fixture@example.invalid")
        write(self.source / ".gitignore", "/logs/\n/MAG_Handoff/state/\n")
        self.new_files = {name: ("fixture file " + name + "\n").encode("utf-8") for name in update.PINS}
        self.old_queue = b"previous reviewed fixture queue\n"
        self.old_queue_sha = hashlib.sha256(self.old_queue).hexdigest()
        self.new_files["scripts/pilot_queue.py"] = b"reviewed new fixture queue\n"
        self.old_core = b"previous reviewed fixture ranking core\n"
        self.old_core_sha = hashlib.sha256(self.old_core).hexdigest()
        self.new_files[update.CORE_PATH] = b"reviewed optimized fixture ranking core\n"
        self.new_files["scripts/pilot_queue_compat.json"] = json.dumps({"schema": 1,
            "from": hashlib.sha256(b"original fixture queue before IO fix\n").hexdigest(),
            "to": self.old_queue_sha}).encode("utf-8")
        for name, data in self.new_files.items():
            if name == "scripts/pilot_code_compat.json":
                continue
            old_data = (self.old_queue if name == "scripts/pilot_queue.py"
                        else self.old_core if name == update.CORE_PATH else data)
            write(self.source / name, old_data)
        git(self.source, "add", "--all")
        git(self.source, "commit", "-m", "old fixture release")
        self.base = git(self.source, "rev-parse", "HEAD")
        self.new_files["scripts/pilot_code_compat.json"] = json.dumps({"schema": 1,
            "purpose": "EASE_CONTIGUOUS_LAYOUT_FIX", "from_queue_sha256": self.old_queue_sha,
            "to_queue_sha256": hashlib.sha256(self.new_files["scripts/pilot_queue.py"]).hexdigest(),
            "input_change": {"path": update.CORE_PATH, "from_sha256": self.old_core_sha,
                "to_sha256": hashlib.sha256(self.new_files[update.CORE_PATH]).hexdigest()}}).encode("utf-8")
        for name, data in self.new_files.items():
            write(self.source / name, data)
        git(self.source, "add", "--all")
        git(self.source, "commit", "-m", "reviewed fixture fix")
        self.target = git(self.source, "rev-parse", "HEAD")
        git(self.area, "clone", "--bare", str(self.source), str(self.remote))
        git(self.area, "clone", "--no-checkout", str(self.remote), str(self.root))
        git(self.root, "checkout", "-B", "main", self.base)
        jobs=[]
        for name in (*update.COMPLETED,"extra"):
            relative="logs/study_pilot/"+update.RUN_ID+"/jobs/"+name+".json"
            recipe=json.dumps(dict(job_id=name,fixture=True)).encode("utf-8")
            write(self.root/relative,recipe)
            jobs.append(dict(id=name,inputs=[dict(path=relative,sha256=hashlib.sha256(recipe).hexdigest()),
                dict(path=update.CORE_PATH,sha256=self.old_core_sha),
                dict(path="scripts/pilot_workload.py",sha256=hashlib.sha256(
                    self.new_files["scripts/pilot_workload.py"]).hexdigest())]))
        self.plan = dict(schema=1, purpose="CALIBRATION_ONLY", jobs=jobs)
        self.plan_sha = update.digest(self.plan)
        self.pilot = self.root / "logs/study_pilot" / update.RUN_ID
        write(self.pilot / "plan.json", json.dumps(self.plan))
        self.ui = self.root / "MAG_Handoff/state/pilot/current.json"
        body = dict(id=update.RUN_ID, plan_sha256=self.plan_sha, state="PART_COMPLETE", done=len(update.COMPLETED))
        write(self.ui, json.dumps(dict(body=body, sha256=update.digest(body))))
        self.confirmed = {}
        records = {"plan": dict(plan=self.plan, root=str(self.root), queue_sha256="old fixture code")}
        for number, name in enumerate(update.COMPLETED):
            path = self.pilot / "queue/attempts" / str(number) / "result.json"
            write(path, json.dumps(dict(job_id=name, status="COMPLETE", fixture=number)))
            sha = update.file_sha(path)
            self.confirmed[name] = sha
            records["attempt_finish:" + str(number)] = dict(job_id=name, status="COMPLETE",
                result_file=str(path), result_sha256=sha)
            write(path.parent / "worker.log", "Preserved completed fixture worker\n")
            write(path.parent / "receipt.json", json.dumps(records["attempt_finish:" + str(number)]))
        db = sqlite3.connect(self.pilot / "queue/queue.sqlite")
        db.execute("create table receipts(name text primary key,payload text,sha256 text)")
        db.executemany("insert into receipts values(?,?,?)", [(name,json.dumps(value),update.digest(value))
                                                             for name,value in records.items()])
        db.commit(); db.close()
        self.pins = {name: hashlib.sha256(data).hexdigest() for name,data in self.new_files.items()}
        self.messages, self.receipt = [], {}
        self.patches = [patch.object(update,"MINIMUM_BASE",self.base), patch.object(update,"PINS",self.pins),
            patch.object(update,"PREVIOUS_CORE_SHA",self.old_core_sha),
            patch.object(update,"PREVIOUS_QUEUE_SHA",self.old_queue_sha),
            patch.object(update,"PLAN_SHA",self.plan_sha), patch.object(update,"COMPLETED",self.confirmed),
            patch.object(update,"validate_origin",lambda url: self.assertEqual(url,str(self.remote))),
            patch.object(update,"running_mag",return_value=[]), patch.object(update,"launch_mag")]
        for entry in self.patches:
            entry.start()
        self.launch = update.launch_mag

    def tearDown(self):
        for entry in reversed(self.patches):
            entry.stop()
        self.temporary.cleanup()

    def run_update(self):
        update.update_and_open(self.root,self.messages.append,self.receipt)

    def test_fast_forward_preserves_state_and_starts_only_after_checks(self):
        standalone=self.root/"STUDENT_UPDATE_PILOT_EASE.py"
        standalone_bytes=b"Untracked delivery fixture; never executed.\n"
        write(standalone,standalone_bytes)
        before, count = update.saved_state(self.root)
        self.assertEqual(count,37)
        def verify_before_launch(root):
            self.assertEqual(git(root,"rev-parse","HEAD"),self.target)
            self.assertEqual(update.saved_state(root)[0],before)
            self.assertEqual(self.receipt["verified_remote_main"],self.target)
            update.verify_installed(root)
        self.launch.side_effect = verify_before_launch
        self.run_update()
        self.launch.assert_called_once_with(self.root)
        self.assertEqual(self.receipt["preserved_complete"],37)
        self.assertEqual(update.saved_state(self.root)[0],before)
        self.assertEqual(git(self.root,"diff","--name-only"),"")
        self.assertEqual(self.receipt["local_head_before"],self.base)
        self.assertEqual(standalone.read_bytes(),standalone_bytes)

    def test_already_current_is_idempotent_and_preserves_additional_results(self):
        git(self.root,"merge","--ff-only",self.target)
        path=self.pilot/"queue/attempts/extra/result.json"
        write(path,json.dumps(dict(job_id="extra",status="COMPLETE")))
        value=dict(job_id="extra",status="COMPLETE",result_file=str(path),result_sha256=update.file_sha(path))
        with sqlite3.connect(self.pilot/"queue/queue.sqlite") as db:
            db.execute("insert into receipts values(?,?,?)",("attempt_finish:extra",json.dumps(value),update.digest(value)))
        before=update.saved_state(self.root)[0]
        self.run_update()
        self.assertEqual(self.receipt["preserved_complete"],38)
        self.assertEqual(git(self.root,"rev-parse","HEAD"),self.target)
        self.assertEqual(update.saved_state(self.root)[0],before)
        self.launch.assert_called_once()

    def test_preflight_refuses_dirty_tree_active_server_and_wrong_plan(self):
        original=(self.root/"scripts/pilot_workload.py").read_bytes()
        write(self.root/"scripts/pilot_workload.py",b"local changes")
        with self.assertRaisesRegex(update.Blocked,"TRACKED_CHANGES_PRESENT"):
            self.run_update()
        self.assertEqual(git(self.root,"rev-parse","HEAD"),self.base)
        self.assertEqual((self.root/"scripts/pilot_workload.py").read_bytes(),b"local changes")
        self.assertTrue(any("scripts/pilot_workload.py" in text for text in self.messages))
        write(self.root/"scripts/pilot_workload.py",original)
        with patch.object(update,"running_mag",return_value=[123]), self.assertRaisesRegex(update.Blocked,"MAG_STILL_RUNNING"):
            self.run_update()
        bad=copy.deepcopy(self.plan);bad["schema"]=2
        write(self.pilot/"plan.json",json.dumps(bad))
        with self.assertRaisesRegex(update.Blocked,"SAVED_PLAN_CHANGED"):
            self.run_update()
        self.launch.assert_not_called()
        self.assertEqual(git(self.root,"rev-parse","HEAD"),self.base)

    def test_missing_git_and_bad_state_do_not_start_or_mutate(self):
        unrelated=self.area/"not_a_clone";unrelated.mkdir()
        with self.assertRaisesRegex(update.Blocked,"MISSING_GIT_CHECKOUT"):
            update.update_and_open(unrelated,self.messages.append,{})
        self.assertEqual(list(unrelated.iterdir()),[])
        raw=self.ui.read_bytes();doc=json.loads(raw);doc["body"]["id"]="f"*32
        doc["sha256"]=update.digest(doc["body"]);write(self.ui,json.dumps(doc))
        with self.assertRaisesRegex(update.Blocked,"SAVED_UI_STATE_CHANGED_OR_DIFFERENT_PLAN"):
            self.run_update()
        self.launch.assert_not_called()
        self.assertEqual(git(self.root,"rev-parse","HEAD"),self.base)

    def test_modified_published_pin_refuses_launch_after_safe_fast_forward(self):
        write(self.source/"scripts/pilot_workload.py",b"unreviewed changed worker")
        git(self.source,"add","scripts/pilot_workload.py");git(self.source,"commit","-m","unreviewed fixture descendant")
        git(self.source,"push",str(self.remote),"main")
        before=update.saved_state(self.root)[0]
        with self.assertRaisesRegex(update.Blocked,"INSTALLED_VERSION_MISMATCH: scripts/pilot_workload.py"):
            self.run_update()
        state_paths = [p for p in self.pilot.rglob("*") if p.is_file()] + [self.ui]
        actual = {p.relative_to(self.root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in state_paths}
        self.assertEqual(actual, before)
        with self.assertRaisesRegex(update.Blocked,"PLAN_INPUT_CHANGED: scripts/pilot_workload.py"):
            update.saved_state(self.root)
        self.launch.assert_not_called()

    def test_cim_failure_is_not_treated_as_no_running_process(self):
        # Stop only the running_mag patch; this exercises the actual CIM adapter.
        self.patches[-2].stop()
        with patch.object(update.subprocess,"run",return_value=SimpleNamespace(returncode=1,stdout="",stderr="failed")), \
                self.assertRaisesRegex(update.Blocked,"MAG_PROCESS_CHECK_FAILED"):
            update.running_mag(self.root)
        with patch.object(update.subprocess,"run",return_value=SimpleNamespace(
                returncode=0,stdout='{"active":[42],"unknown_owned":0}',stderr="")) as call:
            self.assertEqual(update.running_mag(self.root),[42])
            self.assertEqual(call.call_args.kwargs["env"]["MAG_STUDENT_ROOT"],str(self.root))
        with patch.object(update.subprocess,"run",return_value=SimpleNamespace(
                returncode=0,stdout='{"active":[],"unknown_owned":1}',stderr="")), \
                self.assertRaisesRegex(update.Blocked,"MAG_PROCESS_OWNERSHIP_UNCERTAIN"):
            update.running_mag(self.root)
        self.patches[-2].start()

    def test_changed_recipe_is_blocked_before_git_update(self):
        recipe=self.root/self.plan["jobs"][0]["inputs"][0]["path"]
        write(recipe,b'{"changed":true}')
        with self.assertRaisesRegex(update.Blocked,"PLAN_INPUT_CHANGED"):
            self.run_update()
        self.launch.assert_not_called()
        self.assertEqual(git(self.root,"rev-parse","HEAD"),self.base)

    def test_only_exact_reviewed_core_transition_is_allowed(self):
        before, count = update.saved_state(self.root)
        self.assertEqual(count, 37)
        core = self.root / update.CORE_PATH
        write(core, self.new_files[update.CORE_PATH])
        self.assertEqual(update.saved_state(self.root), (before, 37))
        write(core, b"unreviewed alternate core")
        with self.assertRaisesRegex(update.Blocked, "PLAN_INPUT_CHANGED: MAG_REAL/scripts/ranking_core.py"):
            update.saved_state(self.root)
        write(core, self.old_core)
        write(self.root / "scripts/pilot_workload.py", self.new_files[update.CORE_PATH])
        with self.assertRaisesRegex(update.Blocked, "PLAN_INPUT_CHANGED: scripts/pilot_workload.py"):
            update.saved_state(self.root)
        self.launch.assert_not_called()

    def test_confirmed_result_tampering_blocks_before_update(self):
        path = self.pilot / "queue/attempts/0/result.json"
        write(path, json.dumps(dict(job_id=next(iter(self.confirmed)), status="COMPLETE", fixture="modified")))
        with self.assertRaisesRegex(update.Blocked, "SAVED_RESULT_CHANGED"):
            self.run_update()
        self.assertEqual(git(self.root, "rev-parse", "HEAD"), self.base)
        self.launch.assert_not_called()

    def test_git_timeout_preserves_utf8_diagnostic(self):
        error=subprocess.TimeoutExpired(["git","fetch"],60,output="Ошибка соединения".encode("utf-8"))
        with patch.object(update.subprocess,"run",side_effect=error), self.assertRaises(subprocess.TimeoutExpired):
            update.Git(self.root,self.messages.append).call("fetch","origin",visible=True)
        self.assertIn("Ошибка соединения",self.messages)
        self.launch.assert_not_called()


class OriginChecks(unittest.TestCase):
    def test_exact_repository_and_no_embedded_credentials(self):
        for origin in ("git@github.com:faridlesosibirskfinland/project.git",
                       "https://github.com/faridlesosibirskfinland/project.git",
                       "ssh://git@github.com/faridlesosibirskfinland/project.git"):
            update.validate_origin(origin)
        for origin in ("https://token@github.com/faridlesosibirskfinland/project.git",
                       "https://github.com/elsewhere/project.git", "https://example.invalid/faridlesosibirskfinland/project.git",
                       "file:///unrelated/repository"):
            with self.assertRaises(update.Blocked):
                update.validate_origin(origin)


if __name__ == "__main__":
    print("PURPOSE: bounded local Git/state/launch controls; no external network; no MAG process")
    unittest.main(verbosity=2)
