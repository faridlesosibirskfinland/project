#!/usr/bin/env python3
"""Check only the renamed owner entry alongside an old updater; no publication."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from name_owner_handoff import fields


def run(where, args, expected=0):
    result = subprocess.run(args, cwd=where, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            encoding="utf-8", errors="replace", timeout=60)
    if result.returncode != expected:
        raise RuntimeError("Wrong exit: " + str(result.returncode) + "\n" + result.stdout)
    return result.stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", type=Path)
    args = parser.parse_args()
    entry = args.entry.resolve()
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
        (owner / entry.name).write_bytes(data)
        command = [sys.executable, "-I", "-X", "utf8", "-B", "-u", entry.name, "--dry-run"]
        result = run(owner, command)
        assert "PREPARED_TARGET: " + metadata["TARGET"] in result
        assert "UPDATER_FILE: " + entry.name in result
        assert "STATUS: DRY_RUN EXIT: 0" in result
        assert "COMMAND: git fetch" not in result and "COMMAND: git push" not in result
        assert run(owner, ["git", "rev-parse", "HEAD"]) == metadata["BASE"]
        assert old.read_bytes() == old_bytes
        print(result)
        print("PASS: new unique entry accepted beside old updater; old file and HEAD preserved")
        note = owner / "UNRELATED_LOCAL_WORK.txt"
        note.write_text("Preserve unrelated work", encoding="utf-8")
        refused = run(owner, command, expected=2)
        assert "STATUS: BLOCKED EXIT: 2" in refused
        assert note.read_text(encoding="utf-8") == "Preserve unrelated work"
        assert run(owner, ["git", "rev-parse", "HEAD"]) == metadata["BASE"]
        print("PASS: unrelated untracked work is still refused and preserved")
    print("ENTRY_SHA256:", hashlib.sha256(data).hexdigest())
    print("STATUS: PASS_NAMED_OWNER_ENTRY; NETWORK_ACTIONS: none")


if __name__ == "__main__":
    main()
