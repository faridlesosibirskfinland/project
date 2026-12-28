"""Check failure receipts and runtime selection of the new student entry point.

These are launcher fixtures, not scientific model tests. Run via log_task.sh.
"""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import zipfile


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("study_prepare_under_test", ROOT / "scripts/prepare_study.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def require(value, message):
    if not value:
        raise AssertionError(message)


def main():
    with tempfile.TemporaryDirectory(prefix="study_prepare_fixture_", dir=ROOT / "logs") as folder:
        root = Path(folder)
        (root / "scripts").mkdir()
        (root / "logs").mkdir()
        ok, bad = "scripts/ok.py", "scripts/bad.py"
        (root / ok).write_text("import sys\nprint('CHILD_STDOUT')\nprint('CHILD_STDERR',file=sys.stderr)\n", encoding="utf-8")
        (root / bad).write_text("import sys\nprint('CHILD_FAILURE',file=sys.stderr)\nsys.exit(7)\n", encoding="utf-8")
        (root / "scripts/prepare_study.py").write_text("# launcher fixture\n", encoding="utf-8")
        observed = {"platform": "TEST_FIXTURE", "cpu_model": "fixture", "logical_cpus": 2}
        original_query = module.query

        def query(args, timeout=20):
            if args[:2] == ["git", "rev-parse"]:
                return "1" * 40
            if args[:2] == ["git", "status"]:
                return ""
            return original_query(args, timeout)

        def run(checks, options=None):
            output = io.StringIO()
            with patch.object(module, "ROOT", root), patch.object(module, "CHECKS", checks), \
                    patch.object(module, "COMPONENTS", ()), \
                    patch.object(module, "machine_profile", return_value=observed), \
                    patch.object(module, "query", side_effect=query), \
                    contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                code = module.main(options if options is not None else ["--python", sys.executable])
            return code, output.getvalue()

        code, stdout = run((ok, bad))
        require(code == 1 and "CHECK_EXIT: scripts/bad.py 7" in stdout, "child failure masked")
        reports = list((root / "logs").glob("*.json"))
        report = json.loads(reports[0].read_text(encoding="utf-8"))
        require(report["exit"] == 1 and report["status"] == "FAIL", "false receipt status")
        require(report["scientific_launch"] == "BLOCKED" and not report["admission_changed"], "admission changed")
        archive = reports[0].with_suffix(".zip")
        with zipfile.ZipFile(archive) as package:
            require(package.testzip() is None and len(package.namelist()) == 2, "incomplete archive")
            log = package.read(reports[0].with_suffix(".log").name).decode("utf-8")
            require(all(x in log for x in ("CHILD_STDOUT", "CHILD_STDERR", "CHILD_FAILURE", "EXIT: 1")), "lost output")
        print("PASS child stdout/stderr captured; failed child cannot produce PASS; archive contains receipt")

        code, _ = run((ok,))
        require(code == 0 and len(list((root / "logs").glob("*.json"))) == 2, "run logs overwritten")
        code, output = run(("scripts/missing.py",))
        require(code == 2 and "STATUS: BLOCKED EXIT: 2" in output, "missing file not blocked")
        code, output = run((bad,), ["--profile-only"])
        require(code == 0 and "CHILD_FAILURE" not in output and "STATUS: PROFILE_ONLY" in output, "profile-only ran training")
        print("PASS unique runs, missing component refusal, resource-only mode without child execution")

        before = set((root / "logs").glob("*.json"))
        with patch.object(module.zipfile, "ZipFile", side_effect=OSError("fixture disk failure")):
            code, output = run((ok,))
        added = set((root / "logs").glob("*.json")) - before
        require(code == 1 and len(added) == 1 and "SEND_LOG:" in output, "archive failure lost")
        failed_report = json.loads(added.pop().read_text(encoding="utf-8"))
        require(failed_report["status"] == "FAIL" and failed_report["exit"] == 1
                and failed_report["archive_error"] == "OSError", "archive failure left false PASS JSON")
        print("PASS archive failure propagates to JSON, terminal and saved log")

        directory = root / "MAG_REAL/scripts"
        directory.mkdir(parents=True)
        original = {"runtime/python.exe": "2" * 64}
        original_bytes = (json.dumps(original, indent=2) + "\n").encode()
        wheels_bytes = b'{"fixture": true}\n'
        values = {"MAG_REAL/scripts/original.json": original_bytes, "MAG_REAL/scripts/wheels.json": wheels_bytes}
        (root / "SHA256SUMS").write_text("".join(hashlib.sha256(data).hexdigest()+"  "+name+"\n" for name,data in values.items()), encoding="utf-8")
        for name, data in values.items():
            (root / name).write_bytes(data.replace(b"\n", b"\r\n"))
        signature = hashlib.sha256((hashlib.sha256(wheels_bytes).hexdigest()+json.dumps(original, sort_keys=True)).encode()).hexdigest()
        environment = root / "MAG_REAL" / ("env313_"+signature[:16])
        environment.mkdir()
        (environment / "python.exe").write_bytes(b"not executed fixture")
        (environment / "READY").write_text(signature, encoding="utf-8")
        with patch.object(module, "ROOT", root):
            require(module.installed_python() == environment / "python.exe", "CRLF changed signature")
            (environment / "READY").write_text("0"*64, encoding="utf-8")
            try:
                module.installed_python()
            except module.Blocked:
                pass
            else:
                raise AssertionError("wrong runtime signature accepted")
        print("PASS canonical manifest selects installed runtime after CRLF conversion; wrong READY refused")
    print("PASS STUDY_PREPARATION_LAUNCHER_FIXTURES; native Windows acceptance remains open")


if __name__ == "__main__":
    main()
