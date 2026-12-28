#!/usr/bin/env python3
"""Commit native startup evidence and memory; do not alter shipped code or publish."""
import hashlib
from pathlib import Path
import subprocess


def main():
    root = Path(__file__).resolve().parents[1]
    def read(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()
    def run(*args):
        subprocess.run(["git", *args], cwd=root, check=True)
    if read("rev-parse", "HEAD") != "0c62e6a849f7fd0c17e6bca1949f9ac735ef4546" or read("diff", "--cached", "--name-only"):
        raise ValueError("Unexpected local HEAD or staged work")
    docs = ["project/CURRENT_STATE.md", "project/PROJECT_CONTEXT.md",
            "project/README_PROJECT_HISTORY.md", "project/TODO.md"]
    if set(read("diff", "--name-only").splitlines()) != set(docs + ["SHA256SUMS"]):
        raise ValueError("Unexpected changes outside evidence/memory")
    records = {line.split("  ", 1)[1]: line.split("  ", 1)[0]
               for line in (root / "SHA256SUMS").read_text().splitlines()}
    for path in docs:
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != records[path]:
            raise ValueError("Stale document manifest entry")
    run("diff", "--exit-code", "45fc198d633c69e2ea4646a2262fa453025da747", "--", "MAG_REAL", "scripts", "START_MAG.cmd")
    logs = [
        "logs/boot_20261228_140726_aeeeb0bd.log",
        "logs/site_real_20261228_140732_60fe8bba.log",
        "logs/record_native_site_startup_20261228_d5d5b9ef.py",
        "logs/native_site_startup_record_20261228_101458_hQ1B3s.log",
        "logs/native_site_startup_receipt_20261228T071458Z_2f515a6f.json",
        "logs/commit_native_site_startup_20261228_d5d5b9ef.py",
        "logs/research_publication_checkpoint_20261228_100228_E9XifG.log",
    ]
    paths = docs + ["SHA256SUMS"] + logs
    run("add", "-f", "--", *paths)
    if set(read("diff", "--cached", "--name-only").splitlines()) != set(paths):
        raise ValueError("Unexpected staged paths")
    run("diff", "--cached", "--check", "--", ".", ":!logs/*.log")
    run("commit", "-m", "docs: record native Windows server startup without claiming research execution")
    if read("status", "--porcelain"):
        raise ValueError("Dirty worktree after evidence commit")
    print("LOCAL_EVIDENCE_COMMIT:", read("rev-parse", "HEAD"))
    print("NATIVE_SERVER_STARTUP: CONFIRMED_BY_LOGS")
    print("SHIPPED_CODE: unchanged; REMOTE_WRITES: none; SCIENTIFIC_LAUNCH: NOT_READY")


if __name__ == "__main__":
    main()
