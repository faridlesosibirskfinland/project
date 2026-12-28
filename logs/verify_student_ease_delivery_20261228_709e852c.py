#!/usr/bin/env python3
"""Bind the standalone Windows updater to reviewed code and 37 audited results.

Run with scripts/log_task.sh. This does not fetch, launch MAG, or mutate a plan.
"""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import uuid

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/student_update_pilot.py"
DELIVERY = ROOT.parent / "delivery_EASE_PILOT/STUDENT_UPDATE_PILOT_EASE.py"
AUDIT = ROOT / "logs/pilot_third_archive_review_20261228T061237Z_a7506727.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    started = datetime.now(timezone.utc).isoformat()
    print("PURPOSE: bind standalone updater, installed code pins and 37 audited completed results")
    print("START_UTC:", started)
    spec = importlib.util.spec_from_file_location("student_ease_delivery", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert DELIVERY.read_bytes() == SOURCE.read_bytes(), "DELIVERY_COPY_MISMATCH"
    module.verify_installed(ROOT)
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    completed = {row["job_id"]: row["result_sha256"] for row in audit["complete_results"]}
    assert len(completed) == 37 and completed == module.COMPLETED, "AUDITED_COMPLETE_BINDING"
    assert module.PLAN_SHA == audit["plan_sha256"], "PLAN_BINDING"
    assert module.MINIMUM_BASE == audit["published_fix"], "MINIMUM_BASE_BINDING"
    assert module.PINS[module.CORE_PATH] != module.PREVIOUS_CORE_SHA, "CORE_TRANSITION_REQUIRED"
    finish = datetime.now(timezone.utc)
    receipt = dict(
        purpose="Read-only verification of the Windows EASE updater delivery",
        start_utc=started, finish_utc=finish.isoformat(),
        source=SOURCE.relative_to(ROOT).as_posix(), delivery=DELIVERY.relative_to(ROOT.parent).as_posix(),
        helper_sha256=sha(DELIVERY), helper_bytes=DELIVERY.stat().st_size,
        audit_sha256=sha(AUDIT), original_archive_sha256=audit["archive"]["sha256"],
        plan_sha256=module.PLAN_SHA, minimum_release_base=module.MINIMUM_BASE,
        verified_pins=module.PINS, confirmed_results=37,
        code_transition=dict(path=module.CORE_PATH, from_sha256=module.PREVIOUS_CORE_SHA,
                             to_sha256=module.PINS[module.CORE_PATH]),
        native_ease_continuation="PENDING", status="PASS_DELIVERY_BINDINGS", exit=0,
    )
    stem = "student_ease_delivery_" + finish.strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    path = ROOT / "logs" / (stem + ".json")
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print("VERIFIED_PINS:", len(module.PINS))
    print("CONFIRMED_RESULTS:", len(completed))
    print("DELIVERY_SHA256:", receipt["helper_sha256"])
    print("RECEIPT:", path.relative_to(ROOT).as_posix())
    print("FINISH_UTC:", receipt["finish_utc"])
    print("STATUS:", receipt["status"], "EXIT: 0")


if __name__ == "__main__":
    main()
