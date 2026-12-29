#!/usr/bin/env python3
"""Preserve untracked local development receipts without duplicating old evidence.

Maintainer use through log_task.sh. Only top-level logs/*.log and logs/*.json
are eligible; data, environment files and nested worker directories are excluded.
Existing logs are read without changes. The archive is created with a unique name.
"""
from datetime import datetime, timezone
import argparse
import re
import hashlib
import json
from pathlib import Path
import subprocess
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full29", action="store_true", help="Only the 20261229 full-study session")
    parser.add_argument("--close29", action="store_true", help="Only the approved design session")
    args = parser.parse_args()
    tracked = set(subprocess.check_output(["git", "ls-files", "logs"], cwd=ROOT, text=True).splitlines())
    previous = set()
    for relative in tracked:
        if "session_evidence" in relative and relative.endswith(".zip"):
            with zipfile.ZipFile(ROOT / relative) as archive:
                previous.update(Path(name).name for name in archive.namelist())
    candidates = sorted(path for path in (ROOT / "logs").iterdir()
                        if path.is_file() and not path.is_symlink() and path.suffix in {".log", ".json"}
                        and path.relative_to(ROOT).as_posix() not in tracked and path.name not in previous
                        and not path.name.startswith("study_evidence_archive_"))
    if args.full29:
        pattern = re.compile(r"(full29_[a-z0-9_]+|ease_layout_check|full_study_(executor|release)_controls|readiness)_20261229[T_].*")
        candidates = [p for p in candidates if pattern.fullmatch(p.name)]
    if args.close29:
        pattern = re.compile(r"(ease_layout_check|full_study_(executor|release)_controls|readiness)_20261229T(\d{6})Z_.*")
        candidates = [p for p in candidates if p.name.startswith("close29_") or
                      ((match := pattern.fullmatch(p.name)) and match[3] >= "032833")]
    if not candidates or sum(path.stat().st_size for path in candidates) > 20 * 2**20:
        raise RuntimeError("No new receipts or development evidence exceeds 20 MiB")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    output = ROOT / "logs" / ("study_session_evidence_" + stamp + ".zip")
    files = {}
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in candidates:
            data = path.read_bytes()
            name = "logs/" + path.name
            files[name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
            archive.writestr(name, data)
        archive.writestr("manifest.json", json.dumps({
            "purpose": "Development receipts, including failed attempts; not native student acceptance",
            "created_utc": datetime.now(timezone.utc).isoformat(), "files": files,
        }, ensure_ascii=False, indent=2))
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Corrupt evidence archive")
        for name, metadata in files.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != metadata["sha256"]:
                raise RuntimeError("Evidence mismatch: " + name)
    print("ARCHIVE:", output.relative_to(ROOT).as_posix())
    print("FILES:", len(files))
    print("SHA256:", hashlib.sha256(output.read_bytes()).hexdigest())
    print("SOURCE_LOGS: preserved; no raw data or nested directories archived")


if __name__ == "__main__":
    main()
