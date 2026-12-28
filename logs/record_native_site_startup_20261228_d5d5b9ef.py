#!/usr/bin/env python3
"""Preserve the two native startup logs and distinguish startup from research."""
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import uuid


def main():
    root = Path(__file__).resolve().parents[1]
    names = ("boot_20261228_140726_aeeeb0bd.log", "site_real_20261228_140732_60fe8bba.log")
    texts, evidence = [], []
    for name in names:
        raw = (root.parent / "upload" / name).read_bytes()
        text = raw.decode("utf-8").replace("\r\n", "\n")
        if "Traceback" in text or "STATUS=ERROR" in text:
            raise ValueError("Failure present in received log: " + name)
        dest = root / "logs" / name
        if dest.exists():
            if dest.read_bytes() != raw:
                raise ValueError("Existing evidence differs; no overwrite")
        else:
            with dest.open("xb") as output:
                output.write(raw)
        texts.append(text)
        evidence.append({"path": "logs/" + name, "bytes": len(raw),
                         "sha256": hashlib.sha256(raw).hexdigest()})
    boot, site = texts
    if site not in boot or "VERIFIED MAG_WINDOWS\nLAUNCH python.exe\n" not in boot:
        raise ValueError("Boot and child-site startup evidence do not agree")
    urls = [re.findall(r"^MAG_URL=(http://127\.0\.0\.1:[0-9]+/)\s*$", t, re.M) for t in texts]
    if urls != [["http://127.0.0.1:10843/"], ["http://127.0.0.1:10843/"]]:
        raise ValueError("Unexpected or inconsistent native URL")
    header = re.search(r"^TASK=SITE_REAL START=(\S+)", site, re.M)
    when = datetime.fromisoformat(header.group(1))
    libraries = ast.literal_eval(next(line[5:] for line in site.splitlines() if line.startswith("LIBS ")))
    end_status_present = any(re.search(r"^END=.*STATUS=", t, re.M) for t in texts)
    now = datetime.now(timezone.utc)
    receipt = {
        "purpose": "Record native Windows site startup without claiming research or UI acceptance",
        "recorded_utc": now.isoformat(timespec="seconds"), "evidence": evidence,
        "observed_start_local": when.isoformat(),
        "observed_start_utc": when.astimezone(timezone.utc).isoformat(),
        "url": urls[0][0], "libraries": libraries,
        "startup": "SERVER_CREATED_AND_URL_ANNOUNCED", "manifest_check_marker": True,
        "errors_in_supplied_logs": False, "final_exit_status_present": end_status_present,
        "current_liveness": "NOT_PROBED_FROM_THIS_SESSION",
        "rendered_page_acceptance": "NOT_IN_LOGS", "input_state": "NOT_IN_LOGS",
        "student_clicks": "User explicitly stated no site buttons were pressed",
        "command_effect": "boot.py starts the site automatically; it does not start scientific training",
        "full_scientific_release": "NOT_READY; existing F04-F10 remain open",
        "additional_pilot_required": False, "owner_republication_required": False,
        "optional_existing_state_export": "http://127.0.0.1:10843/api/thesis.zip",
        "network_actions": "none", "model_runs": 0,
    }
    name = "native_site_startup_receipt_" + now.strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8] + ".json"
    with (root / "logs" / name).open("x", encoding="utf-8") as output:
        json.dump(receipt, output, ensure_ascii=False, indent=2)
        output.write("\n")
    for item in evidence:
        print("PRESERVED:", item["path"], "SHA256:", item["sha256"])
    print("NATIVE_STARTUP: SERVER_CREATED_AND_URL_ANNOUNCED")
    print("URL:", urls[0][0])
    print("FINAL_EXIT_STATUS_PRESENT:", end_status_present)
    print("RECEIPT: logs/" + name)
    print("RESEARCH_STARTED_BY_BOOT: no; NETWORK_ACTIONS: none")


if __name__ == "__main__":
    main()
