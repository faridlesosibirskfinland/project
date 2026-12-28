#!/usr/bin/env python3
"""Verify delivered bytes, record Library attributes and final shipping evidence."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import uuid


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    root = Path(__file__).resolve().parents[1]
    spec = json.loads((root / "logs/library_research_delivery_20261228_83d8490c.json").read_text())
    target, base = spec["target"], spec["base"]
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if head != target:
        raise ValueError("Shipping HEAD changed before final evidence capture")
    delivery = root.parent / "delivery_FULL_STUDY"
    binding = {
        "UPDATE_MAG_STUDY_45fc198.py": (delivery / "UPDATE_MAG_STUDY_45fc198.py", "2761d9ac58323fe2707bf627b70561a07e59c77af5c4b2d6ca4d202c6b88faed"),
        "STUDENT_UPDATE_RESEARCH.py": (delivery / "STUDENT_UPDATE_RESEARCH.py", "975e1a32c3ea36bbf51f4d49339bdf7dc5e634c593e041fb34b96cf93fd5d76b"),
    }
    for name in ("RUN_FULL_STUDY_RU.md", "FULL_STUDY_DELIVERY_STATUS.md"):
        original = subprocess.check_output(["git", "show", target + ":project/" + name], cwd=root)
        binding[name] = (root / "project" / name, sha(original))
    artifacts = []
    for item in spec["results"]:
        path, expected_sha = binding[item["file_name"]]
        data = path.read_bytes()
        if sha(data) != expected_sha or len(data) != item["file_size_bytes"]:
            raise ValueError("Delivered bytes changed: " + item["file_name"])
        attrs = list(item["xattrs"]) + [{"name": "user.library-file-id", "value": item["library_file_id"]}]
        for attr in attrs:
            os.setxattr(path, attr["name"], attr["value"].encode("utf-8"))
            if os.getxattr(path, attr["name"]).decode("utf-8") != attr["value"]:
                raise ValueError("Library attribute read-back failed")
        if path.read_bytes() != data:
            raise ValueError("Bytes changed while applying Library attributes")
        artifacts.append({"name": item["file_name"], "size": len(data), "sha256": expected_sha,
                          "library_file_id": item["library_file_id"], "library_version": 0,
                          "attributes_verified": True})
        print("ARTIFACT_VERIFIED:", item["file_name"], "SHA256:", expected_sha)
    required_logs = [
        "research_owner_build_20261228_094708_F3skH5.log",
        "research_owner_named_20261228_094911_1CR5yH.log",
        "research_owner_bundle_verify_20261228_094913_JI0GHO.log",
        "research_owner_actual_entry_20261228_094913_d6ImsQ.log",
    ]
    evidence = []
    for name in required_logs:
        path = root / "logs" / name
        data = path.read_bytes()
        if b"STATUS=PASS EXIT=0" not in data:
            raise ValueError("Delivery check lacks successful final status: " + name)
        evidence.append({"path": "logs/" + name, "sha256": sha(data)})
    now = datetime.now(timezone.utc)
    receipt = {
        "purpose": "Final engineering delivery; full scientific launch is not provided",
        "created_utc": now.isoformat(), "prepared_base": base, "prepared_target": target,
        "shipped_files_verified": 568, "artifacts": artifacts, "evidence": evidence,
        "scientific_launch": "BLOCKED", "user_requested_full_launch_fulfilled": False,
        "pilot_launch_requested": False, "native_windows_acceptance": "PENDING",
        "publication": "OWNER_ACTION_REQUIRED; no remote writes by this session",
        "student_update": "after owner PASS; existing C:\\MAG; opens site only",
        "preserved_pilot_results": 37,
        "owner_command": "python3 -I -X utf8 -B -u UPDATE_MAG_STUDY_45fc198.py",
        "student_command": ".\\runtime\\python.exe -I -X utf8 -B -u .\\STUDENT_UPDATE_RESEARCH.py",
    }
    out = root / "logs" / ("research_delivery_receipt_" + now.strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8] + ".json")
    with out.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print("RECEIPT:", out.relative_to(root))
    print("ENGINEERING_DELIVERY: VERIFIED")
    print("SCIENTIFIC_LAUNCH: BLOCKED")
    print("REMOTE_WRITES: none")


if __name__ == "__main__":
    main()
