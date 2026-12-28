"""Capture the independent code-review verdict without rerunning model tests."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

root = Path(__file__).resolve().parents[1]
started = datetime.now(timezone.utc).isoformat()
print("PURPOSE: record independent review of Windows snapshot I/O and exact queue migration")
print("START_UTC:", started)
paths = ("scripts/pilot_queue.py", "scripts/pilot_queue_compat.json",
         "MAG_REAL/scripts/pilot_control.py", "scripts/check_pilot_windows_io.py",
         "scripts/check_pilot_control.py")
hashes = {path: hashlib.sha256((root / path).read_bytes()).hexdigest() for path in paths}
policy = json.loads((root / "scripts/pilot_queue_compat.json").read_text(encoding="utf-8"))
if policy != {"schema": 1,
              "from": "ec1af5a16c5b0a100565d598c97e99af7d36f2266e0e983b5e8692a3531e7e58",
              "to": hashes["scripts/pilot_queue.py"]}:
    raise RuntimeError("REVIEWED_COMPATIBILITY_ENDPOINTS_CHANGED")
result = {
    "schema": "MAG_PILOT_IO_INDEPENDENT_REVIEW_1",
    "started_utc": started,
    "finished_utc": datetime.now(timezone.utc).isoformat(),
    "verdict": "PASS_CODE_REVIEW_NATIVE_WINDOWS_ACCEPTANCE_PENDING",
    "file_sha256": hashes,
    "exact_compatibility": policy,
    "preserved_plan_sha256": "e86cb86f27ab3994618e33d48f1ebcff3ec25300488403e5149b940a2fbc25fb",
    "review_findings": [
        "Resolved: Python dictionary equality allowed numeric-type changes that alter canonical plan SHA; migration now requires canonical digest equality.",
        "Original plan receipt remains immutable. One deterministic append-only transition binds old/new queue SHA, original plan receipt SHA, shared plan SHA and policy-file SHA.",
        "All persisted receipt hashes, pinned inputs and COMPLETE result hashes are checked before the transition record is inserted. Repeated admission is idempotent.",
        "Windows atomic replacement retries only WinError 5/32/33, at most eight calls and 0.81 seconds of configured sleeps. Unrelated or persistent errors remain errors.",
        "The UTF-8 log receives original diagnostics before console output. A cp1252 encoding failure uses escaped console text without losing the UTF-8 diagnostic.",
        "A final telemetry-snapshot error is recorded in the durable part summary without changing the saved process-exit contract.",
        "Win32 snapshot reading grants only read access and shares read/write/delete. Handle ownership passes to CRT and then the Python stream; conversion failures close the owner once.",
        "Controller starts queue with explicit -X utf8 under -I; existing boot already starts webapp with -X utf8. Inactive UI snapshots clear stale active-job/remaining-time display.",
        "No changes to pilot worker, ranking core, source registry, 40 recipes or scientific admission are needed for this repair.",
    ],
    "evidence_inspected": [
        "logs/pilot_native_archive_review_20261228T035632Z_33416b48.json",
        "logs/pilot_queue_io_reviewfix_20261228_065831_mSVV5O.log",
        "diff of pilot_queue.py and pilot_control.py against the current pre-fix parent",
        "focused fixture tests for code-transition rejection, numeric-type tampering, two-result preservation and idempotent resume",
    ],
    "release_requirements": [
        "Include scripts/pilot_queue_compat.json explicitly in SHA256SUMS; the prior build_manifest.py discovers only scripts/*.py and *.sh automatically.",
        "Refresh release manifests only after the reviewed code is final; compatibility.to must equal the final queue file SHA.",
        "Student resumes the same saved plan on Windows; acceptance requires the next native archive and unchanged hashes of the two prior COMPLETE results.",
    ],
    "limitations": [
        "This is independent static/API-contract review plus inspection of existing focused test results, not a second model-test run.",
        "Native FILE_SHARE_DELETE behavior and transient external locks still require Windows replay.",
        "No whole-study duration or 12-hour part size inferred from the first two small jobs.",
    ],
    "primary_references": [
        "https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-createfilew",
        "https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/open-osfhandle?view=msvc-170",
        "https://docs.python.org/3.13/library/msvcrt.html",
    ],
}
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
output = root / "logs" / f"pilot_io_independent_review_{stamp}_{uuid.uuid4().hex[:8]}.json"
with output.open("x", encoding="utf-8", newline="\n") as stream:
    json.dump(result, stream, ensure_ascii=False, indent=2)
    stream.write("\n")
print("QUEUE_SHA256:", hashes["scripts/pilot_queue.py"])
print("CONTROLLER_SHA256:", hashes["MAG_REAL/scripts/pilot_control.py"])
print("COMPATIBILITY: exact source and current destination confirmed")
print("EVIDENCE:", output.relative_to(root).as_posix())
print("FINISH_UTC:", result["finished_utc"])
print("STATUS: PASS_CODE_REVIEW NATIVE_ACCEPTANCE: PENDING EXIT: 0")
