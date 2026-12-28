#!/usr/bin/env python3
"""Prepare the named Ubuntu owner entry without changing its Git payload."""
import hashlib
from pathlib import Path
import runpy
import zipfile


def main():
    root = Path(__file__).resolve().parents[1]
    archive = root / "logs/research_owner_handoff_45fc198/MAG_STUDY_UPDATE_20261228T064708Z_9ee81bbf.zip"
    archive_sha = "71d3ea38d7bd51604b75c32ad1088032c737e1afb77b8223a440b46385677b51"
    target = "45fc198d633c69e2ea4646a2262fa453025da747"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != archive_sha:
        raise ValueError("Owner archive SHA does not match the recorded build")
    source = archive.parent / "UPDATE_MAG_Q10.py"
    with zipfile.ZipFile(archive) as package:
        if package.testzip() is not None:
            raise ValueError("Owner archive CRC failure")
        data = package.read("UPDATE_MAG_Q10.py")
    with source.open("xb") as stream:
        stream.write(data)
    module = runpy.run_path(str(root / "scripts/name_owner_handoff.py"))
    destination = root.parent / "delivery_FULL_STUDY/UPDATE_MAG_STUDY_45fc198.py"
    module["prepare"](source, destination, target)
    print("ARCHIVE_SHA256:", archive_sha)
    print("SCIENTIFIC_LAUNCH: NOT_PROVIDED; engineering update only")


if __name__ == "__main__":
    main()
