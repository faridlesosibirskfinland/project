"""Build and name the already committed owner update without publishing it."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_git_handoff import build
from name_owner_handoff import prepare


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    base = "45fc198d633c69e2ea4646a2262fa453025da747"
    target = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if target != "49488999e4f2cbd3fe15e0903db3078f323fb960":
        raise RuntimeError("The final reviewed target changed")
    destination = ROOT.parent / "delivery_R01_COMPONENTS_20261228"
    archive_path = build(base, "logs/r01_owner_package_20261228", label="STUDY")
    owner = destination / ("UPDATE_MAG_STUDY_" + target[:7] + ".py")
    with tempfile.TemporaryDirectory(prefix="r01_named_owner_", dir=ROOT / "logs") as folder:
        source = Path(folder) / "UPDATE_MAG_Q10.py"
        with zipfile.ZipFile(archive_path) as archive:
            source.write_bytes(archive.read("UPDATE_MAG_Q10.py"))
        prepare(source, owner, target)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    receipt = ROOT / "logs" / ("r01_prepared_delivery_" + stamp + ".json")
    record = dict(base=base, target=target, archive=archive_path.relative_to(ROOT).as_posix(),
        archive_sha256=sha(archive_path), owner_file=str(owner), owner_sha256=sha(owner),
        student_file=str(destination / "STUDENT_UPDATE_RESEARCH.py"),
        student_sha256=sha(destination / "STUDENT_UPDATE_RESEARCH.py"),
        github_publication="PENDING_OWNER_EXECUTION", native_windows_acceptance="PENDING")
    receipt.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("DELIVERY_RECEIPT:", receipt.relative_to(ROOT).as_posix())
    print("OWNER_FILE_BYTES:", owner.stat().st_size)
    print("STATUS: PREPARED_LOCAL; EXTERNAL_PUSH: NONE")


if __name__ == "__main__":
    main()
