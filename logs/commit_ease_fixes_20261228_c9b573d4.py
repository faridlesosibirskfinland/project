#!/usr/bin/env python3
"""Commit the reviewed EASE correction, handoff and evidence; never push."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    result = subprocess.run(["git", *args], cwd=ROOT, check=True,
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.stdout:
        print(result.stdout.rstrip(), flush=True)
    return result.stdout.strip()


def logs(prefixes):
    return [path.relative_to(ROOT).as_posix() for path in sorted((ROOT / "logs").iterdir())
            if path.is_file() and not path.is_symlink() and path.name.startswith(tuple(prefixes))]


def commit(message, files, prefixes):
    git("diff", "--cached", "--quiet")
    files = sorted(set(files + logs(prefixes)))
    for relative in files:
        path = ROOT / relative
        if not path.is_file() or path.is_symlink():
            raise RuntimeError("Missing or unsafe reviewed file: " + relative)
    git("add", "-f", "--", *files)
    git("diff", "--cached", "--check")
    git("commit", "-m", message)
    print("RECORDED_COMMIT:", git("rev-parse", "HEAD"), flush=True)


commit("Fix EASE scoring copies and preserve the calibrated plan across the exact code update", [
    "MAG_REAL/scripts/ranking_core.py", "scripts/pilot_queue.py", "scripts/pilot_code_compat.json",
    "scripts/check_ease_layout.py", "scripts/check_pilot_code_compat.py", "scripts/check_pilot_windows_io.py",
], ["ease_layout_", "pilot_layout_", "pilot_code_", "pilot_queue_layout_", "pilot_windows_io_layout_"])

commit("Deliver the EASE update while preserving all 37 native pilot results", [
    "scripts/name_owner_handoff.py", "scripts/check_named_owner_handoff.py",
    "scripts/student_update_pilot.py", "scripts/check_student_update_pilot.py",
], ["student_ease_", "verify_student_ease_", "owner_ease_"])

commit("Explain the pilot route and record the three-hour continuation release", [
    "MAG_REAL/web/pilot.html", "MAG_REAL/scripts/extension.json", "README.md", "SHA256SUMS",
    "project/CURRENT_STATE.md", "project/FIRST_RUN.md", "project/PROJECT_CONTEXT.md",
    "project/README_PROJECT_HISTORY.md", "project/TODO.md", "project/PILOT_ROUTE_RU.md",
    "project/THIRD_PILOT_REVIEW.md", "scripts/build_manifest.py",
    "logs/commit_ease_fixes_20261228_c9b573d4.py",
], ["pilot_third_", "review_third_", "pilot_route_", "verify_ease_release_",
    "ease_release_manifest_", "ease_release_bindings_", "ease_release_gate_"])

if git("status", "--porcelain", "--untracked-files=normal"):
    raise RuntimeError("Uncommitted files remain; do not build a release yet")
print("STATUS: PASS_LOCAL_COMMITS; NETWORK_WRITES: none")
