#!/usr/bin/env python3
"""Commit completed delivery evidence without changing the shipped release."""
from pathlib import Path
import subprocess


def main():
    root = Path(__file__).resolve().parents[1]
    target = "45fc198d633c69e2ea4646a2262fa453025da747"
    paths = [
        "logs/ease_release_commits_20261228_092335_pCU87P.log",
        "logs/research_commit_receipts_20261228_094626_Hvk9w0.log",
        "logs/research_commit_resume_20261228_094701_OGMU4u.log",
        "logs/research_owner_build_20261228_094708_F3skH5.log",
        "logs/prepare_research_owner_20261228_79f842e5.py",
        "logs/research_owner_named_20261228_094911_1CR5yH.log",
        "logs/research_owner_bundle_verify_20261228_094913_JI0GHO.log",
        "logs/research_owner_actual_entry_20261228_094913_d6ImsQ.log",
        "logs/library_research_delivery_20261228_83d8490c.json",
        "logs/finalize_research_delivery_20261228_83d8490c.py",
        "logs/research_delivery_receipt_20261228T065009Z_6d42c06e.json",
        "logs/research_delivery_finalize_20261228_095009_GAEriL.log",
        "logs/commit_research_delivery_receipts_20261228_83d8490c.py",
    ]
    def read(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()
    def run(*args):
        subprocess.run(["git", *args], cwd=root, check=True)
    if read("rev-parse", "HEAD") != target or read("status", "--porcelain"):
        raise ValueError("Expected clean shipping target before receipt-only commit")
    for path in paths:
        if not (root / path).is_file():
            raise FileNotFoundError(path)
    run("add", "-f", "--", *paths)
    staged = set(read("diff", "--cached", "--name-only").splitlines())
    if staged != set(paths):
        raise ValueError("Unexpected staged paths in receipt commit")
    run("diff", "--cached", "--check", "--", ".", ":!logs/*.log")
    run("commit", "-m", "docs: record verified research engineering delivery and remaining launch blockers")
    parent = read("rev-parse", "HEAD^")
    if parent != target or read("status", "--porcelain"):
        raise ValueError("Unexpected post-commit state")
    print("SHIPPING_TARGET:", target)
    print("LOCAL_RECEIPT_COMMIT:", read("rev-parse", "HEAD"))
    print("SHIPPED_FILES_CHANGED: none")
    print("REMOTE_WRITES: none")
    print("STATUS: PASS_RECEIPT_COMMIT")


if __name__ == "__main__":
    main()
