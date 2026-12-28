"""Verify saved delivery identities and record hashes without publishing."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
AREA = ROOT.parent / "delivery_R01_COMPONENTS_20261228"
TARGET = "49488999e4f2cbd3fe15e0903db3078f323fb960"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    metadata_name = sys.argv[1] if len(sys.argv) > 1 else "library_final_save_receipt.json"
    entries = json.loads((AREA / metadata_name).read_text(encoding="utf-8"))
    active = {}
    for item in entries:
        path = Path(item["local_path"])
        if (item["status"] != "succeeded" or path.parent != AREA
                or path.name != item["file_name"] or path.stat().st_size != item["file_size_bytes"]):
            raise RuntimeError("Saved file identity/name/size mismatch")
        attrs = {entry["name"]: entry["value"] for entry in item["xattrs"]}
        attrs["user.library-file-id"] = item["library_file_id"]
        for name, value in attrs.items():
            if name == "user.library-file-id" and name in os.listxattr(path):
                if os.getxattr(path, name).decode() != value:
                    raise RuntimeError("Unexpected existing Library identity")
            os.setxattr(path, name, value.encode())
            if os.getxattr(path, name).decode() != value:
                raise RuntimeError("Library metadata verification failed")
        active[path.name] = dict(sha256=sha(path), bytes=path.stat().st_size,
                                 saved=True, metadata_verified=True)
        print("SAVED_IDENTITY_VERIFIED:", path.name, "SHA256:", sha(path))
    expected = {
        "UPDATE_MAG_STUDY_4948899.py": "803645e030140fa874f88b2d3bc95af734b12d159c9bf20f9de92c83dd44deb1",
        "STUDENT_UPDATE_RESEARCH_4948899.py": "f8eae63ec10ae779b7b36d10db773aba8f8ef2f79bc5e3ca8ecd1973c9608281",
    }
    if any(active[name]["sha256"] != digest for name, digest in expected.items()):
        raise RuntimeError("Validated executable bytes changed during saving")
    helper = subprocess.check_output(["git", "show", TARGET + ":scripts/student_update_research.py"], cwd=ROOT)
    if helper != (AREA / "STUDENT_UPDATE_RESEARCH_4948899.py").read_bytes():
        raise RuntimeError("Versioned helper differs from the committed tested helper")
    instruction = (AREA / "NEXT_R01_STEPS_RU.md").read_text(encoding="utf-8")
    if "STUDENT_UPDATE_RESEARCH.py" in instruction or TARGET not in instruction:
        raise RuntimeError("Instructions do not identify the delivered version")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    receipt = ROOT / "logs" / ("r01_final_delivery_" + stamp + ".json")
    receipt.write_text(json.dumps({
        "purpose": "Ready R01 engineering handoff; publication remains the owner's action",
        "prepared_target": TARGET, "base": "45fc198d633c69e2ea4646a2262fa453025da747",
        "files": active, "student_alias": "Versioned filename, unchanged tested Python bytes",
        "owner_publication": "PENDING", "native_windows_acceptance": "PENDING",
        "scientific_launch": "NOT_READY", "scientific_admission": "0/122",
        "verified_local_handoff": "logs/r01_final_bundle_install_verify_20261228_112251_aN1Q8N.log",
        "verified_named_entry": "logs/r01_final_named_owner_verify_20261228_112251_3TpxZE.log",
        "verified_actual_copied_controls": "logs/r01_actual_copied_release_control_20261228_112047_jvQWXk.log",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("FINAL_DELIVERY_RECEIPT:", receipt.relative_to(ROOT).as_posix())
    print("STATUS: READY_FOR_OWNER; EXTERNAL_PUSH: NONE")


if __name__ == "__main__":
    main()
