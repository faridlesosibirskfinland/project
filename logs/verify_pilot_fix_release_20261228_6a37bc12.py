#!/usr/bin/env python3
"""One release gate for the current I/O-only pilot correction; no model runs."""
import hashlib
import json
from pathlib import Path
import runpy
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BASE = "c0e39699264a595f565df1b95a8f10e7a3872de1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


print("PURPOSE: validate the assembled pilot I/O release and unchanged scientific inputs")
runpy.run_path(str(ROOT / "scripts/start_mag.py"), run_name="release_verify")["verify"](True)
for name, base in (("original", ROOT), ("extension", ROOT / "MAG_REAL")):
    files = json.loads((ROOT / "MAG_REAL/scripts" / (name + ".json")).read_text(encoding="utf-8"))
    assert all(sha(base / path) == digest for path, digest in files.items()), name
    print("VERIFIED_MANIFEST:", name, "FILES:", len(files))
compat = ROOT / "scripts/pilot_queue_compat.json"
policy = json.loads(compat.read_text(encoding="utf-8"))
assert policy["to"] == sha(ROOT / "scripts/pilot_queue.py")
assert policy["from"] == hashlib.sha256(subprocess.check_output(
    ["git", "show", BASE + ":scripts/pilot_queue.py"], cwd=ROOT)).hexdigest()
manifest = dict((line[66:], line[:64]) for line in (ROOT / "SHA256SUMS").read_text().splitlines())
assert manifest["scripts/pilot_queue_compat.json"] == sha(compat)
pins = ["scripts/pilot_workload.py", "MAG_REAL/scripts/ranking_core.py", "MAG_REAL/scripts/boot.py",
        "MAG_REAL/science/windows.json", "checked/inputs.json"]
for relative in pins:
    assert (ROOT / relative).read_bytes() == subprocess.check_output(
        ["git", "show", BASE + ":" + relative], cwd=ROOT), relative
print("QUEUE_COMPATIBILITY_FROM:", policy["from"])
print("QUEUE_COMPATIBILITY_TO:", policy["to"])
print("UNCHANGED_SCIENTIFIC_PLAN_PINS:", len(pins))
subprocess.run(["git", "diff", "--check"], cwd=ROOT, check=True)
print("STATUS: PASS_RELEASE_GATE; MODEL_RUNS: 0; WINDOWS_NATIVE_ACCEPTANCE: PENDING")
