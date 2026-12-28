"""Local orchestration fixtures for CHECK_R01; never native ML acceptance."""
import contextlib
import ctypes
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_r01_windows as client
from check_q10_windows import sha

PROBE_FIXTURE = "print('R01_RUNTIME_JSON='+__import__('json').dumps(dict(python='fixture',numpy='fixture',scipy='fixture',torch='fixture',platform='NON_NATIVE_ORCHESTRATOR_FIXTURE',training_device='none')),flush=True)"
CHECK_FIXTURE = """from pathlib import Path
import sys
assert '--include-neural' in sys.argv and '-v' in sys.argv
root=Path(__file__).resolve().parents[1]
assert not (root/'MAG_Handoff/state/private.marker').exists()
(root/'logs'/'synthetic-control-only.txt').write_text('isolated fixture')
print('ORCHESTRATOR_FIXTURE_STDOUT',flush=True)
print('ORCHESTRATOR_FIXTURE_STDERR',file=sys.stderr,flush=True)
"""


class WindowsCheckControls(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="r01_windows_fixture_", dir=ROOT / "logs")
        self.root = Path(self.temporary.name) / "source"
        self.root.mkdir()
        for name, value in {
            client.CHECK_PATH: CHECK_FIXTURE.encode(),
            "MAG_REAL/scripts/original.json": b'{"runtime/python.exe":"fixture"}',
            "MAG_REAL/scripts/wheels.json": b'[]',
        }.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value)
        self.manifest()
        private = self.root / "MAG_Handoff/state/private.marker"
        private.parent.mkdir(parents=True)
        private.write_text("production sentinel untouched")
        self.before = private.read_bytes()

    def tearDown(self):
        self.temporary.cleanup()

    def manifest(self):
        names = [client.CHECK_PATH, "MAG_REAL/scripts/original.json", "MAG_REAL/scripts/wheels.json"]
        (self.root / "SHA256SUMS").write_text("".join(sha((self.root/name).read_bytes()) + "  " + name + "\n" for name in names))

    def git(self, root, *args):
        self.assertEqual(root, self.root)
        return "0" * 40 if args == ("rev-parse", "HEAD") else ""

    def run_main(self, args, extra=None):
        stream = io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(stream))
            stack.enter_context(contextlib.redirect_stderr(stream))
            stack.enter_context(patch.object(client, "git", side_effect=self.git))
            stack.enter_context(patch.object(client, "PROBE_CODE", PROBE_FIXTURE))
            for item in extra or []:
                stack.enter_context(item)
            code = client.main(self.root, args)
        receipts = sorted((self.root / "logs").glob("r01_windows_*.json"), key=lambda p:p.stat().st_mtime_ns)
        return code, json.loads(receipts[-1].read_text()), stream.getvalue(), receipts[-1]

    @unittest.skipIf(os.name == "nt", "This refusal control requires a non-Windows host")
    def test_native_refuses_linux_before_git_copy_or_child(self):
        with patch.object(client, "copy_release", side_effect=AssertionError("MUST_NOT_COPY")), patch.object(client, "run_command", side_effect=AssertionError("MUST_NOT_RUN")):
            code, receipt, output, _ = self.run_main([])
        self.assertEqual(code, 2)
        self.assertEqual(receipt["status"], "BLOCKED")
        self.assertNotIn("source_unchanged", receipt)
        self.assertIn("student's Windows", output)

    def test_real_local_copy_child_log_receipt_and_private_state(self):
        locations = []
        original_run = client.run_command
        def run(command, temporary, **kwargs):
            locations.append(temporary)
            return original_run(command, temporary, **kwargs)
        code, receipt, output, path = self.run_main(["--local-control"], [
            patch.object(client, "run_command", side_effect=run),
            patch.object(client, "installed_python", side_effect=AssertionError("NATIVE_ENV_IN_LOCAL_FIXTURE"))])
        self.assertEqual(code, 0)
        self.assertEqual(receipt["status"], "PASS_NON_NATIVE")
        self.assertEqual(receipt["runtime"]["platform"], "NON_NATIVE_ORCHESTRATOR_FIXTURE")
        self.assertEqual(receipt["scientific_run"], "NOT_PERFORMED")
        self.assertTrue(receipt["source_unchanged"])
        self.assertEqual(receipt["isolated_copy_cleanup"], "COMPLETE")
        self.assertTrue(locations and all(not place.exists() for place in locations))
        self.assertEqual((self.root / "MAG_Handoff/state/private.marker").read_bytes(), self.before)
        self.assertIn("ORCHESTRATOR_FIXTURE_STDOUT", output)
        self.assertIn("ORCHESTRATOR_FIXTURE_STDERR", output)
        with zipfile.ZipFile(path.with_suffix(".zip")) as archive:
            self.assertEqual(set(archive.namelist()), {"result.json", "check.log"})
            self.assertEqual(json.loads(archive.read("result.json")), receipt)
            self.assertIn(b"ORCHESTRATOR_FIXTURE_STDERR", archive.read("check.log"))
        code2, _, _, path2 = self.run_main(["--local-control"])
        self.assertEqual(code2, 0)
        self.assertNotEqual(path, path2)

    def test_library_profile_runs_only_new_routes_and_records_separate_scope(self):
        fixture = """from pathlib import Path
import sys
assert '--include-neural' not in sys.argv and '-v' in sys.argv
root=Path(__file__).resolve().parents[1]
assert not (root/'MAG_Handoff/state/private.marker').exists()
print('LIBRARY_ORCHESTRATOR_FIXTURE:'+Path(__file__).name,flush=True)
"""
        for name in client.LIBRARY_CHECKS:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(fixture, encoding="utf-8")
        names = [client.CHECK_PATH, *client.LIBRARY_CHECKS,
                 "MAG_REAL/scripts/original.json", "MAG_REAL/scripts/wheels.json"]
        (self.root / "SHA256SUMS").write_text("".join(
            sha((self.root / name).read_bytes()) + "  " + name + "\n" for name in names))
        probe = "print('R01_RUNTIME_JSON='+__import__('json').dumps(dict(recbole='1.2.1',platform='NON_NATIVE_ORCHESTRATOR_FIXTURE',training_device='none')),flush=True)"
        code, receipt, output, path = self.run_main(["--local-control", "--library"], [
            patch.object(client, "LIBRARY_PROBE_CODE", probe),
            patch.object(client, "installed_python", side_effect=AssertionError("NO_NATIVE_ENV_IN_FIXTURE"))])
        self.assertEqual(code, 0)
        self.assertEqual(receipt["status"], "PASS_NON_NATIVE")
        self.assertEqual(receipt["component_profile"], "R01_LIBRARY_FOUR")
        self.assertEqual(set(receipt["component_methods"]), {"NeuMF", "RecVAE", "DiffRec", "NGCF"})
        self.assertEqual(receipt["completed_controls"], [dict(path=name, exit=0) for name in client.LIBRARY_CHECKS])
        self.assertEqual(receipt["scientific_run"], "NOT_PERFORMED")
        self.assertEqual(receipt["isolated_copy_cleanup"], "COMPLETE")
        self.assertNotIn("ORCHESTRATOR_FIXTURE_STDOUT", output)
        self.assertEqual(output.count("CONTROL LIBRARY_ORCHESTRATOR_FIXTURE:"), 2)
        self.assertEqual((self.root / "MAG_Handoff/state/private.marker").read_bytes(), self.before)
        with zipfile.ZipFile(path.with_suffix(".zip")) as archive:
            self.assertEqual(json.loads(archive.read("result.json")), receipt)

    def test_native_uses_installed_env_for_probe_and_integration(self):
        executable = self.root / "MAG_REAL/env313_fixture/python.exe"
        commands = []
        def run(command, temporary, **kwargs):
            commands.append(command)
            self.assertEqual(command[0], str(executable))
            self.assertEqual(command[1:6], ["-I", "-X", "utf8", "-B", "-u"])
            if kwargs.get("on_line"):
                kwargs["on_line"]('R01_RUNTIME_JSON={"platform":"Windows fixture"}')
            return 0
        code, receipt, _, _ = self.run_main([], [
            patch.object(client, "is_windows", return_value=True),
            patch.object(client, "installed_python", return_value=(executable, "fixture-signature")),
            patch.object(client, "run_command", side_effect=run)])
        self.assertEqual(code, 0)
        self.assertEqual(receipt["runtime_signature"], "fixture-signature")
        self.assertEqual(len(commands), 2)
        self.assertIn("--include-neural", commands[1])
        self.assertIn("-v", commands[1])
        self.assertNotIn(str(self.root / client.CHECK_PATH), commands[1])

    def test_missing_native_environment_blocks_without_install(self):
        code, receipt, output, _ = self.run_main([], [
            patch.object(client, "is_windows", return_value=True),
            patch.object(client, "run_command", side_effect=AssertionError("NO_CHILD_WITHOUT_ENV"))])
        self.assertEqual(code, 2)
        self.assertEqual(receipt["status"], "BLOCKED")
        self.assertIn("CHECK_R01.cmd", output)
        self.assertNotIn("CHECK_Q10.cmd", output)
        self.assertFalse(any((self.root / "MAG_REAL").glob("env313_*")))

    def test_manifest_mismatch_and_native_dependency_override_refused(self):
        with patch.object(client, "run_command", side_effect=AssertionError("UNVERIFIED_EXECUTION")):
            (self.root / client.CHECK_PATH).write_text(CHECK_FIXTURE + "# changed\n")
            code, receipt, _, _ = self.run_main(["--local-control"])
        self.assertEqual(code, 1)
        self.assertIn("VERSION_MISMATCH", receipt["error"])
        code, receipt, _, _ = self.run_main(["--dependency-path", str(self.root)],
            [patch.object(client, "is_windows", return_value=True)])
        self.assertEqual(code, 2)
        self.assertIn("only with --local-control", receipt["error"])

    def test_child_failure_not_masked_and_source_mutation_refused(self):
        (self.root / client.CHECK_PATH).write_text("import sys\nprint('CONTROL_FAIL',file=sys.stderr)\nsys.exit(7)\n")
        self.manifest()
        code, receipt, output, _ = self.run_main(["--local-control"])
        self.assertEqual(code, 1)
        self.assertEqual(receipt["child_exit"], 7)
        self.assertIn("CONTROL_FAIL", output)
        def mutate(command, temporary, **kwargs):
            if kwargs.get("on_line"):
                kwargs["on_line"]('R01_RUNTIME_JSON={"platform":"NON_NATIVE_FIXTURE"}')
            else:
                (self.root / client.CHECK_PATH).write_text("changed during child fixture")
            return 0
        code, receipt, _, _ = self.run_main(["--local-control"],
            [patch.object(client, "run_command", side_effect=mutate)])
        self.assertEqual(code, 1)
        self.assertFalse(receipt["source_unchanged"])

    @unittest.skipIf(os.name == "nt", "POSIX process-group local-control test")
    def test_timeout_and_interrupt_reap_the_isolated_child(self):
        real_popen = subprocess.Popen
        processes = []
        def popen(*args, **kwargs):
            process = real_popen(*args, **kwargs)
            processes.append(process)
            return process
        command = [sys.executable, "-I", "-u", "-c", "import time;print('WAITING_CONTROL',flush=True);time.sleep(60)"]
        with patch.object(client.subprocess, "Popen", side_effect=popen):
            with self.assertRaisesRegex(client.ChildFailure, "CONTROL_TIMEOUT"):
                client.run_command(command, self.root, environment=os.environ.copy(), timeout=0.25)
            with patch.object(client.queue.Queue, "get", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                client.run_command(command, self.root, environment=os.environ.copy(), timeout=10)
            with patch.object(client.threading.Thread, "start", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                client.run_command(command, self.root, environment=os.environ.copy(), timeout=10)
        self.assertEqual(len(processes), 3)
        self.assertTrue(all(process.poll() is not None and process.stdout.closed for process in processes))

    def test_cmd_preserves_runtime_exit_and_is_controller_only(self):
        command = (ROOT / "CHECK_R01.cmd").read_text()
        self.assertIn("runtime\\python.exe", command)
        self.assertIn("scripts\\check_r01_windows.py", command)
        self.assertIn("$rc=$LASTEXITCODE", command)
        self.assertIn('set "rc=%errorlevel%"', command)
        self.assertIn("exit /b %rc%", command)
        self.assertIn("MAG_R01_NO_PAUSE", command)
        self.assertNotIn("pip ", command)
        self.assertNotIn("& git ", command)

    @unittest.skipIf(os.name == "nt", "POSIX descendant lifecycle control")
    def test_descendant_is_stopped_after_its_parent_has_exited(self):
        marker = self.root / "grandchild.pid"
        source = ("import subprocess,sys\n"
            "p=subprocess.Popen([sys.executable,'-I','-c','import time;time.sleep(60)'])\n"
            "from pathlib import Path\nPath(" + repr(str(marker)) + ").write_text(str(p.pid))\n")
        with self.assertRaisesRegex(client.ChildFailure, "CONTROL_TIMEOUT"):
            client.run_command([sys.executable, "-I", "-u", "-c", source], self.root,
                               environment=os.environ.copy(), timeout=0.3)
        pid = int(marker.read_text())
        def running():
            path = Path("/proc") / str(pid) / "stat"
            if not path.exists():
                return False
            # A terminated orphan may wait briefly for container-init reaping.
            return path.read_text().split(") ", 1)[1].split()[0] != "Z"
        for _ in range(50):
            if not running():
                break
            time.sleep(0.02)
        self.assertFalse(running(), "isolated descendant survived cleanup")

    def test_existing_receipt_is_preserved_and_partial_archive_is_removed(self):
        original = client._artifacts
        collisions = []
        def collide(directory, stem, log_path, receipt):
            path = directory / (stem + ".json")
            path.write_bytes(b'{"foreign_receipt":true}\n')
            collisions.append(path)
            return original(directory, stem, log_path, receipt)
        code, receipt, _, _ = self.run_main(["--local-control"], [patch.object(client, "_artifacts", side_effect=collide)])
        self.assertEqual(code, 1)
        self.assertEqual(collisions[0].read_bytes(), b'{"foreign_receipt":true}\n')
        self.assertEqual(receipt["status"], "FAIL")
        self.assertIn("artifact_error", receipt)
        failed = []
        def fail_archive(directory, stem, log_path, receipt):
            failed.append(directory / stem)
            with patch.object(client.zipfile, "ZipFile", side_effect=OSError("synthetic archive failure")):
                return original(directory, stem, log_path, receipt)
        code, receipt, _, _ = self.run_main(["--local-control"], [patch.object(client, "_artifacts", side_effect=fail_archive)])
        self.assertEqual(code, 1)
        self.assertEqual(receipt["status"], "FAIL")
        self.assertFalse(failed[0].with_suffix(".json").exists())
        self.assertFalse(failed[0].with_suffix(".zip").exists())

    def test_windows_job_api_contract_without_claiming_native_execution(self):
        observed = []
        class Function:
            def __init__(self, action):
                self.action = action
            def __call__(self, *args):
                return self.action(*args)
        class Kernel:
            pass
        kernel = Kernel()
        kernel.CreateJobObjectW = Function(lambda attributes, name: observed.append(("create", attributes, name)) or 101)
        def limits(handle, kind, value, length):
            observed.append(("limits", handle, kind, value._obj.BasicLimitInformation.LimitFlags, length))
            self.assertEqual(value._obj.ProcessMemoryLimit, 0)
            self.assertEqual(value._obj.JobMemoryLimit, 0)
            if ctypes.sizeof(ctypes.c_void_p) == 8:
                self.assertEqual(length, 144)
            return 1
        kernel.SetInformationJobObject = Function(limits)
        kernel.OpenProcess = Function(lambda access, inherit, pid: observed.append(("open", access, inherit, pid)) or 202)
        kernel.AssignProcessToJobObject = Function(lambda job, process: observed.append(("assign", job, process)) or 1)
        kernel.CloseHandle = Function(lambda handle: observed.append(("close", handle)) or 1)
        with patch.object(ctypes, "WinDLL", return_value=kernel, create=True):
            job = client._WindowsJob()
            job.assign(303)
            job.close()
            job.close()
        self.assertIn(("create", None, None), observed)
        self.assertIn(("open", 0x0101, False, 303), observed)
        self.assertIn(("assign", 101, 202), observed)
        self.assertEqual([row for row in observed if row[0] == "close"], [("close", 202), ("close", 101)])
        self.assertEqual(observed[1][2:4], (9, 0x2000))

    @unittest.skipIf(os.name == "nt", "Local bootstrap protocol control uses stubbed Windows ownership")
    def test_bootstrap_release_follows_assignment_and_installed_child_exit(self):
        marker = self.root / "ml-started.marker"
        target = [sys.executable, "-I", "-X", "utf8", "-B", "-u", "-c",
                  "from pathlib import Path;Path(" + repr(str(marker)) + ").write_text('after-job');raise SystemExit(7)"]
        events = []
        deny = {"value": True}
        class Job:
            def __init__(self):
                events.append("create")
            def assign(self, pid):
                events.append("assign")
                if marker.exists():
                    raise AssertionError("TARGET_EXECUTED_BEFORE_JOB_ASSIGNMENT")
                if deny["value"]:
                    raise client.Blocked("synthetic job assignment denied")
            def close(self):
                events.append("close")
        def bootstrap(command, temporary):
            return [sys.executable, "-I", "-S", "-X", "utf8", "-B", "-u", "-c", client.WINDOWS_BOOTSTRAP, *command]
        with patch.object(client, "is_windows", return_value=True), patch.object(client, "_WindowsJob", Job), patch.object(client, "_guarded_command", side_effect=bootstrap), patch.object(client.subprocess, "CREATE_NEW_PROCESS_GROUP", 0, create=True):
            with self.assertRaises(client.Blocked):
                client.run_command(target, self.root, environment=os.environ.copy(), timeout=5)
            self.assertFalse(marker.exists())
            deny["value"] = False
            with self.assertRaises(client.ChildFailure) as caught:
                client.run_command(target, self.root, environment=os.environ.copy(), timeout=5)
            self.assertEqual(caught.exception.exit_code, 7)
        self.assertTrue(marker.exists())
        self.assertEqual(events, ["create", "assign", "close", "create", "assign", "close"])
        runtime = self.root / "runtime"
        runtime.mkdir()
        (runtime / "python.exe").write_bytes(b"not executed fixture")
        (runtime / "python313._pth").write_text("python313.zip\n.\n#import site\n")
        guarded = client._guarded_command(target, self.root)
        self.assertEqual(guarded[0], str(runtime / "python.exe"))
        self.assertIn("-S", guarded)
        self.assertEqual(guarded[-len(target):], target)
        (runtime / "python313._pth").write_text("python313.zip\n.\nimport site\n")
        with self.assertRaisesRegex(RuntimeError, "CONTROL_BOOTSTRAP_SITE_DISABLED_REQUIRED"):
            client._guarded_command(target, self.root)


if __name__ == "__main__":
    print("NON_NATIVE_ORCHESTRATOR_CONTROLS; no Windows/ML acceptance claimed", flush=True)
    unittest.main(verbosity=2)
