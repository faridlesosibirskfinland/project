#!/usr/bin/env python3
"""Record verified delivery evidence in a logs-only commit; never publish.

Run once through scripts/log_task.sh. The delivered target remains e402f99.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import uuid

ROOT = Path(__file__).resolve().parents[1]
TARGET = "e402f9980d769de43ab349445be123d9be3ebcd4"
ENTRY_SHA256 = "0f0a63363990afa4ecb5e8e90137dfdddaf91a76fbf2bba74aebb5b57f8ada28"
EVIDENCE = [
    "logs/r01_sqlite_fix_commit_20261228_114732_4itlPW.log",
    "logs/r01_sqlite_fix_commit_fixed_20261228_114758_pg2aPZ.log",
    "logs/r01_sqlite_fix_commit_release_20261228_114807_lXNTUs.log",
    "logs/r01_sqlite_fix_owner_package_20261228_114809_uHgUoA.log",
    "logs/r01_sqlite_fix_handoff_verify_20261228_114814_qQ4hI7.log",
    "logs/r01_sqlite_fix_named_entry_verify_20261228_114814_nt18gA.log",
    "logs/r01_sqlite_fix_delivery_20261228T084810Z_a71917ed.json",
    "logs/record_r01_sqlite_fix_delivery_20261228.py",
]


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


def main():
    if Path.cwd().resolve() != ROOT or git("rev-parse", "HEAD") != TARGET:
        raise RuntimeError("Wrong recording checkout or target")
    if git("status", "--porcelain=v1", "--untracked-files=all"):
        raise RuntimeError("Record from the clean delivered target")
    entry = ROOT.parent / "delivery_R01_SQLITE_FIX_20261228/UPDATE_MAG_STUDY_e402f99.py"
    if hashlib.sha256(entry.read_bytes()).hexdigest() != ENTRY_SHA256:
        raise RuntimeError("Owner entry changed after verification")
    if not os.getxattr(entry, "user.library-file-id").startswith(b"libfile_"):
        raise RuntimeError("Library identity was not attached")
    for path in EVIDENCE:
        if not (ROOT / path).is_file():
            raise FileNotFoundError(path)
    for path, required in (
            (EVIDENCE[4], "VERIFIED_SHIPPED_FILES: 597"),
            (EVIDENCE[5], "STATUS: PASS_NAMED_OWNER_ENTRY; NETWORK_ACTIONS: none")):
        text = (ROOT / path).read_text(encoding="utf-8")
        if required not in text or not text.rstrip().endswith("STATUS=PASS EXIT=0"):
            raise RuntimeError("Incomplete delivery verification: " + path)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    receipt = ROOT / "logs" / ("r01_sqlite_fix_delivery_verified_" + stamp + ".json")
    data = {
        "purpose": "Verified owner package and exact student retry route",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base": "49488999e4f2cbd3fe15e0903db3078f323fb960",
        "delivered_target": TARGET,
        "owner_entry": entry.name,
        "owner_entry_sha256": ENTRY_SHA256,
        "owner_entry_bytes": entry.stat().st_size,
        "library_saved_and_identity_verified": True,
        "handoff_status": "PASS_LOCAL_HANDOFF",
        "named_entry_status": "PASS_NAMED_OWNER_ENTRY",
        "shipped_files_verified": 597,
        "previous_owner_entry_preserved": "UPDATE_MAG_STUDY_4948899.py",
        "student_entry": "scripts/student_update_research.py",
        "student_sequence": ["stop running MAG with Ctrl+C", "run existing updater",
                             "wait for site to open", "double-click CHECK_R01.cmd",
                             "send the new SEND_ARCHIVE ZIP"],
        "publication": "PENDING_OWNER_RUN",
        "corrected_native_windows_acceptance": "PENDING_STUDENT_RUN",
        "received_native_result": "4948899: 6 OK; 1 ERROR; FAIL / EXIT 1",
        "scientific_qualification": "PENDING 122; QUALIFIED 0",
        "read_only_delivery_review": "PASS: scoped claims and platform roles; production unchanged",
        "format_check_failures_preserved": {
            "reason": "Original Windows logs include CRLF and trailing spaces; never normalized",
            "resolution": "Whitespace check scoped to authored files; native evidence retained byte-exact",
            "logs": EVIDENCE[:2],
        },
        "evidence": EVIDENCE,
    }
    with receipt.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    subprocess.run(["git", "add", "-f", "--", *EVIDENCE,
                    receipt.relative_to(ROOT).as_posix()], cwd=ROOT, check=True)
    staged = git("diff", "--cached", "--name-only").splitlines()
    if not staged or any(not path.startswith("logs/") for path in staged):
        raise RuntimeError("Receipt commit must contain logs only")
    subprocess.run(["git", "commit", "-m",
                    "Record verified owner handoff e402f99 and Windows retry route"],
                   cwd=ROOT, check=True)
    if git("status", "--porcelain=v1", "--untracked-files=all"):
        raise RuntimeError("Unexpected worktree changes after recording")
    print("DELIVERED_TARGET:", TARGET)
    print("LOCAL_RECEIPT_COMMIT:", git("rev-parse", "HEAD"))
    print("RECEIPT:", receipt.relative_to(ROOT).as_posix())
    print("STATUS: PASS_RECORDED; GitHub publication and corrected Windows acceptance pending")


if __name__ == "__main__":
    main()
