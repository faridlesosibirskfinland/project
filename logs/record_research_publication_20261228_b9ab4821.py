#!/usr/bin/env python3
"""Record the supplied owner publication and verify GitHub main read-only."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import uuid


def main():
    root = Path(__file__).resolve().parents[1]
    name = "github_update_20261228T065335Z_d7ded617.log"
    source = root.parent / "upload" / name
    raw = source.read_bytes()
    text = raw.decode("utf-8")
    target = "45fc198d633c69e2ea4646a2262fa453025da747"
    base = "e210e3635c06828ebcb5e693ca56a4fba5307dc2"
    fields = {}
    for line in text.splitlines():
        if ": " in line:
            key, value = line.split(": ", 1)
            if key in {"START_UTC", "FINISH_UTC", "PREPARED_BASE", "PREPARED_TARGET", "VERIFIED_REMOTE_MAIN", "STATUS", "PAYLOAD_SHA256"}:
                if key in fields:
                    raise ValueError("Duplicate receipt field: " + key)
                fields[key] = value
    expected = {
        "PREPARED_BASE": base, "PREPARED_TARGET": target,
        "VERIFIED_REMOTE_MAIN": target, "STATUS": "PASS EXIT: 0",
        "PAYLOAD_SHA256": "47ec3c254a6ba2594faa75b77d170d35e818df5c80405eb3c822eb12b85700f0",
    }
    if any(fields.get(key) != value for key, value in expected.items()):
        raise ValueError("Owner receipt does not match the delivered update")
    if "COMMAND: git push origin HEAD:refs/heads/main" not in text:
        raise ValueError("Expected publication action is not recorded")
    dest = root / "logs" / name
    if dest.exists():
        if dest.read_bytes() != raw:
            raise ValueError("Existing log differs; no overwrite")
    else:
        with dest.open("xb") as output:
            output.write(raw)
    print("OWNER_LOG_SHA256:", hashlib.sha256(raw).hexdigest())
    print("OWNER_PUBLICATION: PASS EXIT 0 TARGET", target)
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_TRACE")}
    env.update(GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="Never")
    if env.get("SSL_CERT_FILE"):
        env["GIT_SSL_CAINFO"] = env["SSL_CERT_FILE"]
    result = subprocess.run(["git", "-c", "http.sslVerify=true", "ls-remote", "--heads",
        "https://github.com/faridlesosibirskfinland/project.git", "refs/heads/main"],
        cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, encoding="utf-8", timeout=45)
    if result.returncode:
        print("REMOTE_READ_ERROR:", result.stderr.strip())
        raise RuntimeError("ls-remote failed: " + str(result.returncode))
    if result.stdout.split() != [target, "refs/heads/main"]:
        raise ValueError("Remote main differs from the attached successful owner publication")
    print("INDEPENDENT_REMOTE_MAIN:", target)
    stamp = datetime.now(timezone.utc)
    receipt = {
        "purpose": "Record owner publication and the limits of the student terminal excerpt",
        "recorded_utc": stamp.isoformat(timespec="seconds"),
        "owner_log": "logs/" + name, "owner_log_sha256": hashlib.sha256(raw).hexdigest(),
        "owner_fields": fields, "independent_remote_main": target,
        "network_writes": "none", "owner_republication_required": False,
        "student_evidence": "User supplied create-mode tail ending Admin@Dmitry UCRT64 /c/MAG (main)",
        "student_final_head": "NOT_SHOWN", "student_update_exit_code": "NOT_SHOWN",
        "native_site_startup": "PENDING", "scientific_launch": "BLOCKED",
        "pilot_resume_requested": False,
        "next_student_command_git_bash": "cd /c/MAG && ./runtime/python.exe -I -X utf8 -B -u MAG_REAL/scripts/boot.py",
        "next_student_evidence": "fresh C:\\MAG\\logs\\boot_*.log; site audit ZIP if available",
        "known_ui_text_issue": "Published student_update_research.py retains an obsolete part-stops NEXT_ACTION; direct site boot does not execute this helper",
    }
    out = root / "logs" / ("research_publication_receipt_" + stamp.strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8] + ".json")
    with out.open("x", encoding="utf-8") as output:
        json.dump(receipt, output, ensure_ascii=False, indent=2)
        output.write("\n")
    print("RECEIPT:", out.relative_to(root))
    print("STATUS: PASS_PUBLICATION_RECORD; WINDOWS_SITE_ACCEPTANCE: PENDING")
    print("NETWORK_WRITES: none; MODEL_RUNS: 0")


if __name__ == "__main__":
    main()
