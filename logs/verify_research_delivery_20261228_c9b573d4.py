#!/usr/bin/env python3
"""Verify the engineering delivery without claiming a scientific release."""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import uuid

ROOT = Path(__file__).resolve().parents[1]
BASE = "e210e3635c06828ebcb5e693ca56a4fba5307dc2"


def need(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


started = datetime.now(timezone.utc).isoformat()
count = 0
for line in (ROOT / "SHA256SUMS").read_text().splitlines():
    path = ROOT / line[66:]
    need(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(ROOT)
         and sha(path) == line[:64], "Manifest mismatch: " + line[66:])
    count += 1
for name in ("MAG_REAL/science/methods.json", "MAG_REAL/science/stage.json", "checked/scope.json"):
    previous = subprocess.run(["git", "show", BASE + ":" + name], cwd=ROOT, check=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout
    need(previous == (ROOT / name).read_bytes(), "Historical scientific scope/evidence changed: " + name)
rows = json.loads((ROOT / "MAG_REAL/science/methods.json").read_text())
need(len(rows) == 122 and all(row["admission"] == "PENDING" for row in rows), "Scientific gate changed")
spec = importlib.util.spec_from_file_location("research_delivery_guard", ROOT / "scripts/student_update_research.py")
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
helper.verify_installed(ROOT)
delivery = ROOT.parent / "delivery_FULL_STUDY/STUDENT_UPDATE_RESEARCH.py"
need(delivery.read_bytes() == (ROOT / "scripts/student_update_research.py").read_bytes(), "Student delivery changed")
need(len(helper.COMPLETED) == 37 and len(helper.PINS) == 22, "Wrong student scope")
for name in ("RUN_FULL_STUDY_RU.md", "FULL_STUDY_DELIVERY_STATUS.md"):
    doc = ROOT / "project" / name
    for link in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", doc.read_text()):
        if "://" not in link:
            need((doc.parent / link).resolve().is_file(), "Broken evidence link: " + link)
deleted = subprocess.run(["git", "diff", "--name-only", "--diff-filter=D", BASE, "--"],
                         cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout
need(not deleted.strip(), "Unexpected tracked deletion")
env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_TRACE")}
if env.get("SSL_CERT_FILE"):
    env["GIT_SSL_CAINFO"] = env["SSL_CERT_FILE"]
remote = subprocess.run(["git", "-c", "http.sslVerify=true", "ls-remote", "--heads",
    "https://github.com/faridlesosibirskfinland/project.git", "refs/heads/main"], cwd=ROOT, env=env,
    stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True, timeout=60, check=True).stdout.split()
need(remote == [BASE, "refs/heads/main"], "Remote changed; rebuild handoff base")
record = dict(purpose="Engineering release verification; scientific launch remains blocked",
    start_utc=started, finish_utc=datetime.now(timezone.utc).isoformat(), status="PASS_ENGINEERING_DELIVERY", exit=0,
    scope=dict(methods=122, cells=538, blocks=68, operations=1214), verified_shipped_files=count,
    preserved_native_pilot_results=37, student_pins=22, student_delivery_sha256=sha(delivery),
    published_base=BASE, scientific_launch="BLOCKED", user_requested_full_launch_fulfilled=False,
    scientific_admissions=0, native_windows_acceptance="PENDING", remote_publication_performed=False)
path = ROOT / "logs" / ("research_delivery_bindings_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8] + ".json")
with path.open("x", encoding="utf-8") as output:
    json.dump(record, output, ensure_ascii=False, indent=2)
    output.write("\n")
print("VERIFIED_SHIPPED_FILES:", count)
print("STUDENT_PINS: 22; PRESERVED_NATIVE_RESULTS: 37")
print("REMOTE_BASE:", BASE)
print("SCIENTIFIC_LAUNCH: BLOCKED; FULL_LAUNCH_REQUEST_FULFILLED: false")
print("RECEIPT:", path.relative_to(ROOT).as_posix())
