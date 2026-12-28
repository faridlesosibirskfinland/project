#!/usr/bin/env python3
"""Check the named owner entry and exact legacy leftovers; no publication.

Pass the real entry for delivery verification. --template-test exercises the
current template with an inert payload before the release commit exists.
"""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from name_owner_handoff import fields, prepare, PREVIOUS_OWNER_ARTIFACTS


def run(where, args, expected=0):
    result = subprocess.run(args, cwd=where, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            encoding="utf-8", errors="replace", timeout=60)
    if result.returncode != expected:
        raise RuntimeError("Wrong exit: " + str(result.returncode) + "\n" + result.stdout)
    return result.stdout.strip()


def check(entry):
    entry = entry.resolve()
    data = entry.read_bytes()
    metadata = fields(data)
    assert entry.name == "UPDATE_MAG_STUDY_" + metadata["TARGET"][:7] + ".py"
    assert entry.name in metadata["ALLOWED_UNTRACKED"]
    with tempfile.TemporaryDirectory(prefix="named_owner_handoff_", dir=ROOT / "logs") as folder:
        owner = Path(folder) / "owner"
        run(ROOT, ["git", "clone", "--shared", "--no-checkout", "--", str(ROOT), str(owner)])
        run(owner, ["git", "checkout", "-B", "main", metadata["BASE"]])
        run(owner, ["git", "remote", "set-url", "origin", "git@github.com:faridlesosibirskfinland/project.git"])
        old = owner / "UPDATE_MAG_Q10.py"
        old_bytes = b"# Existing old updater fixture: preserve this file.\n"
        old.write_bytes(old_bytes)
        legacy = {}
        for name in sorted(PREVIOUS_OWNER_ARTIFACTS | {"UPDATE_MAG_Q10.cmd"}):
            if name == entry.name:
                continue
            content = ("Retained legacy artifact fixture: " + name + "\n").encode("utf-8")
            (owner / name).write_bytes(content)
            legacy[name] = content
        (owner / entry.name).write_bytes(data)
        command = [sys.executable, "-I", "-X", "utf8", "-B", "-u", entry.name, "--dry-run"]
        result = run(owner, command)
        assert "PREPARED_TARGET: " + metadata["TARGET"] in result
        assert "UPDATER_FILE: " + entry.name in result
        assert "STATUS: DRY_RUN EXIT: 0" in result
        assert "COMMAND: git fetch" not in result and "COMMAND: git push" not in result
        assert run(owner, ["git", "rev-parse", "HEAD"]) == metadata["BASE"]
        assert old.read_bytes() == old_bytes
        assert all((owner / name).read_bytes() == content for name, content in legacy.items())
        print(result)
        print("PASS: unique entry accepted beside exact Q10/STUDY c0/e210 legacy files and ZIPs; all files and HEAD preserved")
        note = owner / "UNRELATED_LOCAL_WORK.txt"
        note.write_text("Preserve unrelated work", encoding="utf-8")
        refused = run(owner, command, expected=2)
        assert "STATUS: BLOCKED EXIT: 2" in refused
        assert 'UNTRACKED: "UNRELATED_LOCAL_WORK.txt"' in refused
        assert note.read_text(encoding="utf-8") == "Preserve unrelated work"
        assert run(owner, ["git", "rev-parse", "HEAD"]) == metadata["BASE"]
        print("PASS: unrelated untracked work is named in the log, refused and preserved")
        note.unlink()  # Remove only this disposable test fixture.
        wrong_name = "UPDATE_MAG_STUDY_0000000.py"
        assert wrong_name not in metadata["ALLOWED_UNTRACKED"]
        wrong = owner / wrong_name
        wrong.write_text("Unapproved target fixture\n", encoding="utf-8")
        refused = run(owner, command, expected=2)
        assert 'UNTRACKED: "' + wrong_name + '"' in refused
        assert "STATUS: BLOCKED EXIT: 2" in refused
        assert wrong.read_text(encoding="utf-8") == "Unapproved target fixture\n"
        wrong.unlink()
        print("PASS: a different target-named updater is refused; no wildcard script exemption")
        archive = owner / "MAG_STUDY_UPDATE_c0e3969.zip"
        archive.unlink()
        archive.symlink_to("README.md")
        refused = run(owner, command, expected=2)
        assert "must be a regular file, not a symbolic link" in refused
        assert "STATUS: BLOCKED EXIT: 2" in refused
        assert archive.is_symlink()
        assert run(owner, ["git", "rev-parse", "HEAD"]) == metadata["BASE"]
        assert not (owner / ".git/FETCH_HEAD").exists()
        print("PASS: a symlink with an approved archive name is refused without network or refs changes")
    print("ENTRY_SHA256:", hashlib.sha256(data).hexdigest())
    print("STATUS: PASS_NAMED_OWNER_ENTRY; NETWORK_ACTIONS: none")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", type=Path, nargs="?")
    parser.add_argument("--template-test", action="store_true")
    args = parser.parse_args()
    if bool(args.entry) == args.template_test:
        parser.error("Pass either an entry file or --template-test")
    if args.entry:
        check(args.entry)
        return
    from build_git_handoff import render_updater
    base = "e210e3635c06828ebcb5e693ca56a4fba5307dc2"
    target = run(ROOT, ["git", "rev-parse", "HEAD"])
    with tempfile.TemporaryDirectory(prefix="owner_template_", dir=ROOT / "logs") as folder:
        area = Path(folder)
        source = area / "UPDATE_MAG_Q10.py"
        source.write_bytes(render_updater(base, target, b"Inert local dry-run fixture; never publish."))
        entry = area / ("UPDATE_MAG_STUDY_" + target[:7] + ".py")
        prepare(source, entry, target)
        rejected = area / "rejected" / "UPDATE_MAG_STUDY_0000000.py"
        try:
            prepare(source, rejected, "0" * 40)
        except ValueError:
            assert not rejected.exists()
        else:
            raise AssertionError("A source bound to a different target was accepted")
        print("PASS: source target mismatch produces no delivery artifact")
        check(entry)
    print("SCOPE: current updater template only; inert payload; final bundle still requires delivery verification")


if __name__ == "__main__":
    main()
