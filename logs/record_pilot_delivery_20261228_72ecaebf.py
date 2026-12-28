#!/usr/bin/env python3
"""Record the already verified owner artifact without publishing or rewriting refs."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

root = Path(__file__).resolve().parents[1]
entry = root.parent / "delivery_PILOT_FIX_e210e36/UPDATE_MAG_STUDY_e210e36.py"
data = entry.read_bytes()
digest = hashlib.sha256(data).hexdigest()
assert digest == "a0fd3cd5511151aded5d6260fa0403f8ddf96e92d5fc57a45c7d729c65f5dd29"
copy = root / "logs/PILOT_IO_FIX_e210e36" / entry.name
with copy.open("xb") as stream:
    stream.write(data)
record = {
    "schema": "MAG_PILOT_IO_DELIVERY_1",
    "purpose": "Verified owner handoff for the first native Windows pilot correction",
    "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "status": "READY_FOR_OWNER_PUBLICATION_AND_STUDENT_NATIVE_ACCEPTANCE",
    "published_base": "c0e39699264a595f565df1b95a8f10e7a3872de1",
    "prepared_target": "e210e3635c06828ebcb5e693ca56a4fba5307dc2",
    "entry_name": entry.name,
    "entry_bytes": len(data),
    "entry_sha256": digest,
    "bundle_sha256": "721deb8148f418f6e25d5974dc4987488349d2e3b2435259e42c4d9412017b9d",
    "shipped_files_verified": 547,
    "archive_evidence_sha256": "4b2371cbc7872b260b432ba4e47c1d7973890ada2f4480bc0a4fa8eddf88fe44",
    "unchanged_student_plan_sha256": "e86cb86f27ab3994618e33d48f1ebcff3ec25300488403e5149b940a2fbc25fb",
    "completed_jobs_to_preserve": 2,
    "remaining_jobs": 38,
    "next_settings": {"hours": 1.5, "parts": 1, "action": "resume"},
    "owner_command": "python3 -I -X utf8 -B -u " + entry.name,
    "owner_next_result": "VERIFIED_REMOTE_MAIN equals prepared_target and STATUS PASS EXIT 0; send SEND_LOG",
    "student_next_result": "Same-plan Windows resume and new MAG_pilot ZIP, preserving both previous COMPLETE results",
    "publication": "Owner action; no remote writes by assistant",
    "native_fix_acceptance": "PENDING",
    "artifact_storage": "Standalone artifact saved; metadata and original SHA verified. No private storage IDs in this record.",
    "verification_logs": [
        "logs/pilot_fix_remote_base_20261228_070146_MHJO4H.log",
        "logs/pilot_fix_release_gate_20261228_070121_xDl79B.log",
        "logs/pilot_fix_bundle_verify_20261228_070213_PnZako.log",
        "logs/pilot_fix_named_verify_20261228_070213_a2Wk4h.log",
    ],
    "history_note": "This delivery receipt is committed after the prepared target to avoid recursive bundling; it changes no shipped code or manifests.",
}
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
path = root / "logs" / ("pilot_io_delivery_" + stamp + ".json")
with path.open("x", encoding="utf-8", newline="\n") as stream:
    json.dump(record, stream, ensure_ascii=False, indent=2)
    stream.write("\n")
print("PURPOSE:", record["purpose"])
print("PREPARED_TARGET:", record["prepared_target"])
print("ENTRY:", copy.relative_to(root))
print("DELIVERY_RECEIPT:", path.relative_to(root))
print("STATUS:", record["status"])
