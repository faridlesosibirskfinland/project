#!/usr/bin/env python3
"""Verify the generated owner package using only a disposable local clone.

Run with scripts/log_task.sh and the generated logs/MAG_STUDY_UPDATE_*.zip path.
The actual updater executes only --dry-run. Bundle fetch/fast-forward below use
the local payload. No command fetches from, or pushes to, an external server.
"""
from __future__ import annotations

import argparse
import ast
import base64
import gzip
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_git_handoff import render_updater


def require(value, message):
    if not value:
        raise RuntimeError(message)


def run(where, *args):
    result = subprocess.run(args, cwd=where, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            encoding="utf-8", errors="replace", timeout=60)
    require(result.returncode == 0, "Local verification failed: " + result.stdout)
    return result.stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    archive_path = args.archive.resolve()
    require(archive_path.is_relative_to(ROOT / "logs"), "Use a package from this checkout's logs/")
    with zipfile.ZipFile(archive_path) as archive:
        require(set(archive.namelist()) == {"UPDATE_MAG_Q10.py", "UPDATE_MAG_Q10.cmd"}, "Unexpected archive members")
        require(all(item.file_size < 50 * 2**20 for item in archive.infolist()), "Package exceeds size bound")
        require(archive.testzip() is None, "Corrupt package")
        source = archive.read("UPDATE_MAG_Q10.py")
    fields = {}
    wanted = {"BASE", "TARGET", "BUNDLE_SHA256", "BUNDLE_SIZE", "BUNDLE_DATA"}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
            if key in wanted:
                fields[key] = ast.literal_eval(node.value)
    require(set(fields) == wanted, "Missing package metadata")
    payload = gzip.decompress(base64.b64decode(fields["BUNDLE_DATA"]))
    require(len(payload) == fields["BUNDLE_SIZE"] and hashlib.sha256(payload).hexdigest() == fields["BUNDLE_SHA256"],
            "Payload binding failed")
    require(source == render_updater(fields["BASE"], fields["TARGET"], payload), "Unexpected updater code")
    require(fields["TARGET"] == run(ROOT, "git", "rev-parse", "HEAD"), "Package is not the committed delivery")
    with tempfile.TemporaryDirectory(prefix="study_handoff_verify_", dir=ROOT / "logs") as folder:
        owner = Path(folder) / "owner"
        run(ROOT, "git", "clone", "--shared", "--no-checkout", "--", str(ROOT), str(owner))
        run(owner, "git", "checkout", "-B", "main", fields["BASE"])
        run(owner, "git", "remote", "set-url", "origin", "git@github.com:faridlesosibirskfinland/project.git")
        updater = owner / "UPDATE_MAG_Q10.py"
        updater.write_bytes(source)
        print(run(owner, sys.executable, "-I", "-X", "utf8", "-B", "-u", str(updater), "--dry-run"))
        bundle = owner / "logs/update.bundle"
        bundle.write_bytes(payload)
        run(owner, "git", "bundle", "verify", "logs/update.bundle")
        run(owner, "git", "fetch", "--no-tags", "--no-write-fetch-head", "logs/update.bundle", "HEAD")
        run(owner, "git", "merge", "--ff-only", "--no-edit", fields["TARGET"])
        require(run(owner, "git", "rev-parse", "HEAD") == fields["TARGET"], "Owner checkout did not reach target")
        count = 0
        for line in (owner / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            expected, relative = line[:64], line[66:]
            path = owner / relative
            require(path.resolve().is_relative_to(owner) and path.is_file() and not path.is_symlink(), "Invalid shipped file")
            require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, "Shipped checksum mismatch: " + relative)
            count += 1
        require(run(owner, "git", "diff", "--name-only") == "", "Verifier changed tracked content")
        print("VERIFIED_SHIPPED_FILES:", count)
    print("BASE:", fields["BASE"])
    print("TARGET:", fields["TARGET"])
    print("ARCHIVE:", archive_path.relative_to(ROOT).as_posix())
    print("ARCHIVE_SHA256:", hashlib.sha256(archive_path.read_bytes()).hexdigest())
    print("STATUS: PASS_LOCAL_HANDOFF; NETWORK_ACTIONS: none; GitHub publication remains the owner's action")


if __name__ == "__main__":
    main()
