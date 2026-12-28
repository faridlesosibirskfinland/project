#!/usr/bin/env python3
"""Capture independent static/fixture-log review; do not rerun tests or start MAG."""
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import uuid

root = Path(__file__).resolve().parents[1]
started = datetime.now(timezone.utc).isoformat()
print("PURPOSE: independent review of the exact-clone student update/start helper")
print("START_UTC:", started)
paths = ("scripts/student_update_pilot.py", "scripts/check_student_update_pilot.py")
hashes = {path: hashlib.sha256((root / path).read_bytes()).hexdigest() for path in paths}
assert hashes[paths[0]] == "fdd8a1e3439cad46870d70fa9a02519d521fdfb1ccef124c32be1c6e8671a3d5"
module = ast.parse((root / paths[0]).read_text(encoding="utf-8"))
constants = {}
for node in module.body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        name = node.targets[0].id
        if name in {"FIX_TARGET", "RUN_ID", "PLAN_SHA", "PINS", "COMPLETED"}:
            constants[name] = ast.literal_eval(node.value)
assert constants["FIX_TARGET"] == "e210e3635c06828ebcb5e693ca56a4fba5307dc2"
assert constants["PLAN_SHA"] == "e86cb86f27ab3994618e33d48f1ebcff3ec25300488403e5149b940a2fbc25fb"
for relative, checksum in constants["PINS"].items():
    actual = subprocess.check_output(["git", "show", constants["FIX_TARGET"] + ":" + relative], cwd=root)
    assert hashlib.sha256(actual).hexdigest() == checksum, relative
logs = ["logs/student_update_review_controls_20261228_073106_rrPUj4.log",
        "logs/student_update_final_guard_20261228_073229_a6s5Ds.log"]
assert all("STATUS=PASS EXIT=0" in (root / path).read_text(encoding="utf-8") for path in logs)
report = {
    "schema": "MAG_STUDENT_UPDATE_INDEPENDENT_REVIEW_1",
    "started_utc": started,
    "finished_utc": datetime.now(timezone.utc).isoformat(),
    "verdict": "PASS_STATIC_AND_EXISTING_FOCUSED_LOG_REVIEW",
    "native_windows_helper_and_resumed_queue_acceptance": "PENDING",
    "file_sha256": hashes,
    "fix_target": constants["FIX_TARGET"],
    "unchanged_plan_sha256": constants["PLAN_SHA"],
    "verified_pins_from_published_fix_tree": constants["PINS"],
    "required_preserved_result_sha256": constants["COMPLETED"],
    "existing_test_logs_read": logs,
    "test_scope": "Nine local Git/state/launch fixtures passed, then one affected fast-forward fixture passed after final guards. No tests rerun by reviewer.",
    "reviewed_properties": [
        "Existing clone and main branch are required; origin must be the exact project and must not contain credentials.",
        "No git init, reset, clean, stash, forced history change, result rewrite or remote Git push is performed.",
        "Git fetch followed by explicit ff-only merge permits only a descendant containing the fixed target; installed queue/controller/compatibility and five frozen scientific inputs are verified before launch.",
        "Saved plan canonical hash and SQLite root binding identify the original Windows clone. Unknown or absent state cannot become a fresh plan.",
        "Plan, job recipe pins, UI envelope, all SQLite receipt digests and the three exact complete result hashes are checked.",
        "Every existing pilot-area file and current.json are snapshotted before and after the update; SQLite is inspected through an in-memory copy, and neither state nor results are rewritten.",
        "Path containment and size bounds precede state content reads. SQLite has an additional direct containment check independent of directory traversal behavior.",
        "Known root-owned executable with unavailable CommandLine produces an explicit uncertainty block; CIM errors, invalid JSON and timeouts cannot be interpreted as no running MAG.",
        "The helper checks active processes only for its root and never terminates another process. The helper's own PID is excluded from the ambiguity test.",
        "Tracked modifications are preserved and named on refusal. An untracked standalone copy does not block the normal fast-forward and remains byte-identical in the fixture.",
        "Git timeout output is decoded and retained; remote URL output is kept private. The UTF-8 log is written before terminal output, with escaped fallback for an incompatible terminal encoding.",
        "START_MAG is requested only after remote/local equality, pinned source verification, repeated closed-server checks and complete state preservation. PASS_UPDATE_READY does not claim successful server startup or Windows scientific acceptance.",
    ],
    "resolved_findings": [
        "Owned executable with null CommandLine was previously omitted by the process filter; now unknown_owned blocks the operation.",
        "Pre-existing changed job recipes could pass a before/after-only state check; all unique frozen plan inputs are now verified.",
        "Explicit SQLite containment now guards the direct read even if Windows junction traversal differs from ordinary directory traversal.",
        "The fast-forward fixture now contains an untracked standalone helper and asserts preservation of its bytes.",
    ],
    "limits": [
        "CIM selection, Windows filesystem behavior and CREATE_NEW_CONSOLE launch were reviewed statically and through local adapters, not executed on native Windows.",
        "A missing Git clone or unresolved local changes must return a concrete BLOCKED log; this helper does not create a repository or discard existing work.",
        "External concurrent user changes after the last guard are outside the completed helper check; the student must leave the previous MAG closed until this helper starts it.",
    ],
}
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
output = root / "logs" / ("student_update_independent_review_" + stamp + ".json")
with output.open("x", encoding="utf-8", newline="\n") as stream:
    json.dump(report, stream, ensure_ascii=False, indent=2)
    stream.write("\n")
print("HELPER_SHA256:", hashes[paths[0]])
print("FIX_TARGET:", constants["FIX_TARGET"])
print("VERIFIED_PUBLISHED_SOURCE_PINS:", len(constants["PINS"]))
print("CONFIRMED_COMPLETE_RESULTS_TO_PRESERVE:", len(constants["COMPLETED"]))
print("EVIDENCE:", output.relative_to(root).as_posix())
print("FINISH_UTC:", report["finished_utc"])
print("STATUS: PASS_INDEPENDENT_REVIEW NATIVE_ACCEPTANCE: PENDING EXIT: 0")
