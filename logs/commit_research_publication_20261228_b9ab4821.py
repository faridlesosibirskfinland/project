#!/usr/bin/env python3
"""Commit the observed publication, project memory and the received raw log."""
import hashlib
from pathlib import Path
import subprocess


def main():
    root = Path(__file__).resolve().parents[1]
    expected_head = "1f00e691b54c2b5c393dbf54ab8acb2bf6aa1313"
    def read(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()
    def run(*args):
        subprocess.run(["git", *args], cwd=root, check=True)
    if read("rev-parse", "HEAD") != expected_head or read("diff", "--cached", "--name-only"):
        raise ValueError("Unexpected local HEAD or staged work")
    docs = ["project/CURRENT_STATE.md", "project/PROJECT_CONTEXT.md",
            "project/README_PROJECT_HISTORY.md", "project/TODO.md"]
    changed = set(read("diff", "--name-only").splitlines())
    if changed != set(docs + ["SHA256SUMS"]):
        raise ValueError("Unexpected edits outside publication memory")
    records = {}
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        records[name] = digest
    for path in docs:
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != records[path]:
            raise ValueError("Changed document has stale manifest entry: " + path)
    run("diff", "--exit-code", "45fc198d633c69e2ea4646a2262fa453025da747", "--", "MAG_REAL", "scripts", "START_MAG.cmd")
    print("SHIPPED_EXECUTABLE_CODE: unchanged from 45fc198")
    print("CHANGED_DOCUMENT_MANIFEST_ENTRIES: 4 verified")
    logs = [
        "logs/github_update_20261228T065335Z_d7ded617.log",
        "logs/record_research_publication_20261228_b9ab4821.py",
        "logs/research_publication_record_20261228_100121_GXFGR2.log",
        "logs/research_publication_receipt_20261228T070127Z_905185f5.json",
        "logs/research_publication_manifest_20261228_100204_ckybge.log",
        "logs/commit_research_publication_20261228_b9ab4821.py",
        "logs/research_delivery_receipt_commit_20261228_095029_7L5mJR.log",
    ]
    paths = docs + ["SHA256SUMS"] + logs
    run("add", "-f", "--", *paths)
    if set(read("diff", "--cached", "--name-only").splitlines()) != set(paths):
        raise ValueError("Unexpected staged paths")
    run("diff", "--cached", "--check", "--", ".", ":!logs/*.log")
    run("commit", "-m", "docs: record owner publication 45fc198 and pending Windows site startup")
    if read("status", "--porcelain"):
        raise ValueError("Unexpected dirty worktree after publication record")
    print("LOCAL_RECEIPT_COMMIT:", read("rev-parse", "HEAD"))
    print("PUBLISHED_MAIN: 45fc198d633c69e2ea4646a2262fa453025da747")
    print("OWNER_REPUBLICATION_REQUIRED: no")
    print("SCIENTIFIC_LAUNCH: BLOCKED; NATIVE_SITE_STARTUP: PENDING")
    print("REMOTE_WRITES: none")


if __name__ == "__main__":
    main()
