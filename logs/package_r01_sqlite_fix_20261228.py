#!/usr/bin/env python3
"""Build the reviewed SQLite test fix from published 4948899; no network writes.

Run from the repository root through scripts/log_task.sh after committing the
reviewed sources and evidence. Existing delivery files are never overwritten.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BASE = "49488999e4f2cbd3fe15e0903db3078f323fb960"
sys.path.insert(0, str(ROOT / "scripts"))
from build_git_handoff import build
from name_owner_handoff import fields, prepare


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if Path.cwd().resolve() != ROOT:
        raise RuntimeError("Run from the repository root")
    target = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    entry = ROOT.parent / "delivery_R01_SQLITE_FIX_20261228" / (
        "UPDATE_MAG_STUDY_" + target[:7] + ".py")
    if entry.exists():
        raise FileExistsError("Keep the existing owner entry: " + str(entry))
    if sha256(ROOT / "MAG_REAL/scripts/executor_core.py") != (
            "2865e49affb3a5e29678898ab0fcf0dbc94e8b34728ba1cec82fe84ec8faf86f"):
        raise RuntimeError("Production executor differs from the reviewed scope")
    if sha256(ROOT / "scripts/check_r01_catalog_integration.py") != (
            "ee1110b9145f4c3fbbc72ca15bfac0d6b0dfa9c8065bcc170d5ae96249f35f5c"):
        raise RuntimeError("Test script differs from the reviewed fix")
    archive = build(BASE, "logs/r01_sqlite_fix_handoff_20261228", "STUDY")
    source = archive.with_suffix(".py")
    with zipfile.ZipFile(archive) as package:
        with source.open("xb") as stream:
            stream.write(package.read("UPDATE_MAG_Q10.py"))
    prepare(source, entry, target)
    metadata = fields(entry.read_bytes())
    if "UPDATE_MAG_STUDY_4948899.py" not in metadata["ALLOWED_UNTRACKED"]:
        raise RuntimeError("Previous owner entry compatibility is absent")
    receipt = {
        "purpose": "Prepared owner delivery for explicit SQLite test connection closure",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base": BASE,
        "target": target,
        "owner_entry": entry.name,
        "owner_entry_sha256": sha256(entry),
        "archive": archive.relative_to(ROOT).as_posix(),
        "archive_sha256": sha256(archive),
        "bundle_sha256": metadata["BUNDLE_SHA256"],
        "manifest_sha256": sha256(ROOT / "SHA256SUMS"),
        "shipped_files": len((ROOT / "SHA256SUMS").read_text().splitlines()),
        "production_executor_unchanged": True,
        "scientific_qualification": "PENDING 122; QUALIFIED 0",
        "publication": "PENDING_OWNER_RUN",
        "corrected_native_windows_acceptance": "PENDING_STUDENT_RUN",
        "local_handoff_verification": "PENDING_SEPARATE_VERIFICATION",
        "student_update_entry": "scripts/student_update_research.py",
        "student_action_after_site_opens": "CHECK_R01.cmd",
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    receipt_path = ROOT / "logs" / ("r01_sqlite_fix_delivery_" + stamp + ".json")
    with receipt_path.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print("DIRECT_ENTRY:", entry)
    print("RECEIPT:", receipt_path.relative_to(ROOT).as_posix())
    print("STATUS: PREPARED; publication and corrected native acceptance remain pending")


if __name__ == "__main__":
    main()
