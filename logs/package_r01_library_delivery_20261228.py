"""Prepare exact Ubuntu owner and Windows student entries; no network writes."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BASE = "e402f9980d769de43ab349445be123d9be3ebcd4"
sys.path.insert(0, str(ROOT / "scripts"))
from build_git_handoff import build
from name_owner_handoff import fields, prepare


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if Path.cwd().resolve() != ROOT:
        raise RuntimeError("Run from the repository root")
    target = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    destination = ROOT.parent / "delivery_R01_LIBRARY_20261228"
    owner = destination / ("UPDATE_MAG_STUDY_" + target[:7] + ".py")
    student = destination / ("STUDENT_UPDATE_RESEARCH_" + target[:7] + ".py")
    if owner.exists() or student.exists():
        raise FileExistsError("Keep the existing versioned delivery entries")
    archive = build(BASE, "logs/r01_library_handoff_20261228", "STUDY")
    source = archive.with_suffix(".py")
    with zipfile.ZipFile(archive) as package, source.open("xb") as stream:
        stream.write(package.read("UPDATE_MAG_Q10.py"))
    prepare(source, owner, target)
    with student.open("xb") as stream:
        stream.write((ROOT / "scripts/student_update_research.py").read_bytes())
    compile(student.read_bytes(), str(student), "exec")
    metadata = fields(owner.read_bytes())
    if "UPDATE_MAG_STUDY_e402f99.py" not in metadata["ALLOWED_UNTRACKED"]:
        raise RuntimeError("Previous owner entry compatibility is absent")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    path = ROOT / "logs" / ("r01_library_delivery_prepared_" + stamp + ".json")
    receipt = dict(purpose="R01 four-library-route delivery", created_utc=datetime.now(timezone.utc).isoformat(),
        base=BASE, target=target, archive=archive.relative_to(ROOT).as_posix(), archive_sha256=sha(archive),
        bundle_sha256=metadata["BUNDLE_SHA256"], owner_entry=owner.name, owner_sha256=sha(owner),
        student_entry=student.name, student_sha256=sha(student),
        manifest_sha256=sha(ROOT / "SHA256SUMS"),
        source_files=len((ROOT / "SHA256SUMS").read_text().splitlines()),
        previous_native_result="e402f99: PASS_NATIVE_COMPONENTS, seven groups",
        new_windows_entry="CHECK_R01_LIBRARY.cmd", old_native_groups_rerun=False,
        publication="PENDING_OWNER_RUN", new_native_library_acceptance="PENDING_STUDENT_RUN",
        scientific_launch="NOT_READY", scientific_qualification="PENDING 122; QUALIFIED 0",
        separate_delivery_verification="PENDING")
    with path.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print("OWNER_ENTRY:", owner)
    print("STUDENT_ENTRY:", student)
    print("STUDENT_SHA256:", sha(student))
    print("RECEIPT:", path.relative_to(ROOT).as_posix())
    print("STATUS: PREPARED; publication and native library check pending")


if __name__ == "__main__":
    main()
