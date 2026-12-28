#!/usr/bin/env python3
"""Bind the standalone student helper to published source and observed results."""
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import uuid
import warnings
import zipfile

root = Path(__file__).resolve().parents[1]
source = root / "scripts/student_update_pilot.py"
data = source.read_bytes()
with warnings.catch_warnings():
    warnings.simplefilter("error", SyntaxWarning)
    compile(data, source.name, "exec")
fields = {}
for node in ast.parse(data).body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        if node.targets[0].id in {"FIX_TARGET", "RUN_ID", "PLAN_SHA", "PINS", "COMPLETED"}:
            fields[node.targets[0].id] = ast.literal_eval(node.value)
assert len(fields) == 5
assert fields["FIX_TARGET"] == "e210e3635c06828ebcb5e693ca56a4fba5307dc2"
for relative, expected in fields["PINS"].items():
    published = subprocess.check_output(["git", "show", fields["FIX_TARGET"] + ":" + relative], cwd=root)
    assert hashlib.sha256(published).hexdigest() == expected, relative
    assert (root / relative).read_bytes() == published, "Unexpected local core change: " + relative
archive = root.parent / "upload/MAG_pilot_ae2c9d06ced84851a9ff6e7bc8e1645e (1).zip"
with zipfile.ZipFile(archive) as z:
    # Check only the new helper's frozen constants, not the already verified full ZIP.
    results = {}
    for name in z.namelist():
        if name.endswith("/result.json"):
            result = z.read(name)
            results[json.loads(result)["job_id"]] = hashlib.sha256(result).hexdigest()
    assert all(results.get(job) == sha for job, sha in fields["COMPLETED"].items())
    plan = json.loads(z.read("plan.json"))
    plan_hash = hashlib.sha256(json.dumps(plan, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    assert plan_hash == fields["PLAN_SHA"]
destination = root.parent / "delivery_STUDENT_UPDATE_e210e36"
destination.mkdir(exist_ok=True)
entry = destination / "STUDENT_UPDATE_PILOT_e210e36.py"
with entry.open("xb") as stream:
    stream.write(data)
assert entry.read_bytes() == data
assert "user.library-file-id" not in os.listxattr(entry)
record = dict(schema="MAG_STUDENT_HELPER_DELIVERY_1", purpose="Verified direct student update to the already published pilot fix",
    created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    artifact=entry.name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
    published_fix=fields["FIX_TARGET"], verified_pins=len(fields["PINS"]),
    verified_complete_results=len(fields["COMPLETED"]), plan_sha256=fields["PLAN_SHA"],
    source="scripts/student_update_pilot.py", owner_republication_required=False,
    native_helper_execution="PENDING", native_fix_acceptance="PENDING")
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
receipt = root / "logs" / ("student_helper_delivery_" + stamp + ".json")
with receipt.open("x", encoding="utf-8", newline="\n") as stream:
    json.dump(record, stream, ensure_ascii=False, indent=2)
    stream.write("\n")
print("PURPOSE:", record["purpose"])
print("ENTRY:", entry.name, "BYTES:", len(data))
print("ENTRY_SHA256:", record["sha256"])
print("PUBLISHED_SOURCE_PINS:", len(fields["PINS"]), "OBSERVED_COMPLETE_RESULTS:", len(fields["COMPLETED"]))
print("RECEIPT:", receipt.relative_to(root))
print("STATUS: PASS_DELIVERY_BINDINGS; NETWORK_ACTIONS: none; MODEL_RUNS: 0; WINDOWS_NATIVE: PENDING")
