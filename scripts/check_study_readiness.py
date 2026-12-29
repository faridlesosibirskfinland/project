"""Read-only admission audit of shipped code. No network, training or real data access."""

from collections import Counter
import json
from pathlib import Path
import tempfile
from datetime import datetime, timezone
import sys
import uuid

from study_inventory import ROOT, CODE, SCIENCE, build, sha, read
from thesis import Study, Rejected
from full_study_approval import REVIEWED_RELEASE_SHA256
from full_study_release import SCOPE, RELEASE_RELATIVE_PATH
from boot import verify, need


def main():
    verify(ROOT)
    matrix = json.loads(json.dumps(build()))
    need(matrix == read(ROOT / "project/FULL_STUDY_MATRIX.json"), "STALE_MATRIX")
    sys.path[:0] = [str(ROOT / "checked/scripts"), str(ROOT / "scripts")]
    from full_core import FullInputs

    with tempfile.TemporaryDirectory(dir=ROOT / "logs") as tmp:
        study = Study(Path(tmp), read(ROOT / "checked/scope.json"), {"purpose": "ADMISSION_AUDIT"})
        study.bind_full_inputs(FullInputs(ROOT, Path(tmp), study.plan))
        state = study.snapshot()
        need(not study.allowed(), "AUDIT_ONLY_FOR_BLOCKED_BUILD")
        try:
            study.command(dict(action="start", id=""))
        except Rejected:
            need(not study.busy() and not state["id"], "BLOCKED_QUEUE_STARTED")
        else:
            raise RuntimeError("START_NOT_REJECTED")
        study.close()
    factories = Counter(row["factory"] or "missing" for row in matrix["cells"])
    unresolved = [
        k
        for k in matrix["blocks"]
        if any(cell["factory"] is None and cell["block"] == k for cell in matrix["cells"])
    ]
    need(
        state["qualified"] == 0
        and not state["reviewed_release"]
        and state["plan_sha256"] == matrix["plan_sha256"],
        "RECHECK_READINESS",
    )
    receipt = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        scope=SCOPE,
        status="BLOCKED",
        source_manifest=sha(ROOT / "SHA256SUMS"),
        plan_sha256=matrix["plan_sha256"],
        release_anchor=REVIEWED_RELEASE_SHA256,
        manifest_present=(ROOT / RELEASE_RELATIVE_PATH).is_file(),
        loader=state["admission"]["release"]["loader"],
        protocol=state["admission"]["protocol"],
        gate=state["admission"]["gate"],
        server_refused_start=True,
        combinations_ready=0,
        blocks_ready=0,
        component_routes=factories,
        missing_blocks=unresolved,
        native_windows="UNVERIFIED",
        run="NOT_STARTED",
        local_data_directory=(ROOT / "data").is_dir(),
        methods_registry_sha256=sha(SCIENCE / "methods.json"),
        wheels_sha256=sha(CODE / "wheels.json"),
        matrix_sha256=sha(ROOT / "project/FULL_STUDY_MATRIX.json"),
    )
    name = datetime.now(timezone.utc).strftime("readiness_%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8] + ".json"
    with (ROOT / "logs" / name).open("x", encoding="utf-8") as file:
        json.dump(receipt, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(json.dumps(receipt, ensure_ascii=False))
    print("RECEIPT=logs/" + name)


if __name__ == "__main__":
    main()
