#!/usr/bin/env python3
"""Exercise the generated updater with disposable local Git repositories.

No network operation is used. Only the test process replaces the origin checker
with an exact check for its disposable bare repository. Production URL validation
is exercised separately. Run through scripts/log_task.sh from the project root.
"""

import contextlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def require(condition, reason):
    if not condition:
        raise AssertionError(reason)


def main():
    (ROOT / "logs").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="handoff fixture ", dir=ROOT / "logs") as folder:
        area = Path(folder)
        env = dict(os.environ)
        env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull,
                   GIT_CONFIG_NOSYSTEM="1", GIT_TERMINAL_PROMPT="0")
        for key in list(env):
            if key.startswith("GIT_TRACE") or key == "GIT_CURL_VERBOSE":
                env.pop(key)

        def git(where, *args):
            require(where.resolve().is_relative_to(area), "fixture command escaped its directory")
            result = subprocess.run(["git", *map(str, args)], cwd=where, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    encoding="utf-8", errors="replace", timeout=60)
            if result.returncode:
                raise RuntimeError("Fixture git " + str(args[0]) + ": " + result.stdout)
            return result.stdout.strip()

        remote = area / "origin.git"
        git(area, "init", "--bare", "--initial-branch=main", remote)
        author = area / "author"
        git(area, "init", "--initial-branch=main", author)
        git(author, "config", "user.name", "MAG fixture")
        git(author, "config", "user.email", "mag-fixture@example.invalid")
        (author / "scripts").mkdir()
        shutil.copyfile(ROOT / "scripts/build_git_handoff.py", author / "scripts/build_git_handoff.py")
        (author / ".gitignore").write_text("/logs/\n", encoding="utf-8")
        (author / "README.md").write_text("base\n", encoding="utf-8")
        git(author, "add", ".")
        git(author, "commit", "-m", "fixture base")
        base = git(author, "rev-parse", "HEAD")
        git(author, "remote", "add", "origin", remote)
        git(author, "push", "origin", "main")
        (author / "README.md").write_text("prepared Q10 update\n", encoding="utf-8")
        git(author, "add", "README.md")
        git(author, "commit", "-m", "fixture prepared update")
        target = git(author, "rev-parse", "HEAD")
        build = subprocess.run([sys.executable, "-B", "scripts/build_git_handoff.py", "--base", base],
                               cwd=author, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, encoding="utf-8", timeout=60)
        require(build.returncode == 0, "builder failed: " + build.stdout)
        archives = list((author / "logs").glob("MAG_Q10_UPDATE_*.zip"))
        require(len(archives) == 1, "one archive expected")
        with zipfile.ZipFile(archives[0]) as package:
            require(package.testzip() is None, "generated ZIP is damaged")
            source = package.read("UPDATE_MAG_Q10.py")
            launcher = package.read("UPDATE_MAG_Q10.cmd")
            require(b"set \"rc=%errorlevel%\"\r\n" in launcher, "CMD must preserve Python status")

        def clone(name, location=remote):
            path = area / name
            git(area, "clone", "--", location, path)
            (path / "UPDATE_MAG_Q10.py").write_bytes(source)
            (path / "UPDATE_MAG_Q10.cmd").write_bytes(launcher)
            return path

        owner = clone("owner")
        dry = clone("dry")
        dirty = clone("dirty")
        stale = clone("stale")
        corrupt = clone("corrupt")

        def namespace(path, origin=remote, replace_origin=True):
            scope = {"__name__": "test_updater", "__file__": str(path / "UPDATE_MAG_Q10.py")}
            exec(compile(source, "UPDATE_MAG_Q10.py", "exec"), scope)
            if replace_origin:
                def fixture_origin(instance):
                    for args in (["remote", "get-url", "--all", "origin"],
                                 ["remote", "get-url", "--push", "--all", "origin"]):
                        require(instance.value(args) == str(origin), "unexpected fixture origin")
                scope["validate_origin"] = fixture_origin
            return scope

        def instance(scope, path):
            lines = []
            obj = scope["Git"](path, lines.append)
            obj.env.update(env)
            return obj, lines

        scope = namespace(dry, replace_origin=False)
        permitted = scope["allowed_origin"]
        for url in ("https://github.com/faridlesosibirskfinland/project.git",
                    "git@github.com:faridlesosibirskfinland/project.git",
                    "ssh://git@github.com/faridlesosibirskfinland/project.git"):
            require(permitted(url), "valid origin refused")
        for url in ("https://secret@github.com/faridlesosibirskfinland/project.git",
                    "https://github.com.evil.example/faridlesosibirskfinland/project.git",
                    "https://github.com/other/project.git", str(remote)):
            require(not permitted(url), "invalid origin accepted")
        git(dry, "remote", "set-url", "origin", "https://github.com/faridlesosibirskfinland/project.git")
        old_refs = git(dry, "show-ref")
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            require(scope["main"](["--dry-run"]) == 0, "dry-run failed")
        require(git(dry, "show-ref") == old_refs, "dry-run changed refs")
        require(not (dry / ".git/FETCH_HEAD").exists(), "dry-run performed a fetch")
        logs = list((dry / "logs").glob("github_update_*.log"))
        require(len(logs) == 1 and "STATUS: DRY_RUN EXIT: 0\n" in logs[0].read_text(),
                "dry-run did not save its final status")
        print("PASS strict GitHub origin validation and local-only dry-run with a complete log")

        (dirty / "README.md").write_text("uncommitted owner work\n", encoding="utf-8")
        scope = namespace(dirty)
        command, lines = instance(scope, dirty)
        try:
            scope["update"](command)
        except scope["Blocked"]:
            pass
        else:
            raise AssertionError("dirty working tree was accepted")
        require(git(dirty, "rev-parse", "HEAD") == base, "dirty HEAD changed")
        require(not (dirty / ".git/FETCH_HEAD").exists(), "dirty refusal performed a fetch")
        require((dirty / "README.md").read_text() == "uncommitted owner work\n", "owner changes lost")
        print("PASS dirty working tree refused before fetch without changing the owner file")

        scope = namespace(corrupt)
        scope["BUNDLE_SHA256"] = "0" * 64
        command, lines = instance(scope, corrupt)
        try:
            scope["update"](command)
        except scope["Blocked"]:
            pass
        else:
            raise AssertionError("damaged payload was accepted")
        require(not (corrupt / ".git/FETCH_HEAD").exists(), "damaged payload performed a fetch")
        print("PASS damaged embedded bundle refused before fetch")

        scope = namespace(owner)
        command, lines = instance(scope, owner)
        (owner / "logs").mkdir(exist_ok=True)
        try:
            require(scope["update"](command) == "PASS", "update did not pass")
        except Exception:
            print("\n".join(lines))
            raise
        require(git(owner, "rev-parse", "HEAD") == target, "local target mismatch")
        require(git(remote, "rev-parse", "refs/heads/main") == target, "remote target mismatch")
        require((owner / "README.md").read_text() == "prepared Q10 update\n", "wrong target content")
        require(scope["update"](command) == "NOOP", "second update was not a NOOP")
        print("PASS exact-target fast-forward publication and repeated NOOP")

        # A separate bare fixture tests a rejected push and the retry without
        # changing the state of the main successful fixture.
        retry_remote = area / "retry-origin.git"
        git(area, "init", "--bare", "--initial-branch=main", retry_remote)
        git(author, "push", str(retry_remote), base + ":refs/heads/main")
        retry = clone("retry", retry_remote)
        (retry / "logs").mkdir()
        hook = retry_remote / "hooks/pre-receive"
        hook.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        hook.chmod(0o700)
        scope = namespace(retry, retry_remote)
        command, lines = instance(scope, retry)
        try:
            scope["update"](command)
        except RuntimeError as error:
            require("push" in str(error), "expected a push failure")
        else:
            raise AssertionError("rejecting push hook was ignored")
        require(git(retry, "rev-parse", "HEAD") == target, "failed push lost the local commit")
        require(git(retry_remote, "rev-parse", "refs/heads/main") == base, "rejected push changed remote")
        hook.unlink()
        require(scope["update"](command) == "PASS", "publication retry failed")
        require(git(retry_remote, "rev-parse", "refs/heads/main") == target, "retry target mismatch")
        print("PASS failed push preserved the local target; the same updater completed the retry")

        (author / "README.md").write_text("newer remote work\n", encoding="utf-8")
        git(author, "add", "README.md")
        git(author, "commit", "-m", "fixture newer work")
        ahead = git(author, "rev-parse", "HEAD")
        git(author, "push", "origin", "main")
        scope = namespace(stale)
        command, lines = instance(scope, stale)
        try:
            scope["update"](command)
        except scope["Blocked"]:
            pass
        else:
            raise AssertionError("unexpected newer remote was accepted")
        require(git(stale, "rev-parse", "HEAD") == base, "stale update changed local HEAD")
        require((stale / "README.md").read_text() == "base\n", "stale update changed working files")
        require(git(remote, "rev-parse", "refs/heads/main") == ahead, "newer remote was overwritten")
        print("PASS newer remote main refused without merging or overwriting it")
        print("RESULT: all local Git handoff fixtures passed; no network or project ref changes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
