#!/usr/bin/env python3
"""Commit the reviewed engineering release, keeping scientific admission closed."""
from pathlib import Path
import argparse
import subprocess

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--from-group", type=int, choices=range(1, 5), default=1)
start_group = parser.parse_args().from_group
group_number = 0


def git(*args):
    result = subprocess.run(["git", *args], cwd=ROOT, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.stdout:
        print(result.stdout.rstrip(), flush=True)
    result.check_returncode()
    return result.stdout.strip()


def commit(message, files, prefixes):
    global group_number
    group_number += 1
    if group_number < start_group:
        return
    files += [p.relative_to(ROOT).as_posix() for p in (ROOT / "logs").iterdir()
              if p.is_file() and not p.is_symlink() and p.name.startswith(tuple(prefixes))]
    for relative in files:
        if not (ROOT / relative).is_file() or (ROOT / relative).is_symlink():
            raise RuntimeError("Invalid reviewed file: " + relative)
    staged = set(git("diff", "--cached", "--name-only").splitlines())
    if not staged <= set(files):
        raise RuntimeError("Staged files outside this reviewed commit group")
    git("add", "-f", "--", *sorted(set(files)))
    # Preserve raw stdout/stderr logs byte-for-byte, including unittest's
    # trailing space before an interrupted progress line. Lint all other files.
    git("diff", "--cached", "--check", "--", ".", ":(exclude)logs/*.log")
    git("commit", "-m", message)
    print("RECORDED_COMMIT:", git("rev-parse", "HEAD"), flush=True)


commit("Connect explicit Random and SLIM routes to the R01 scientific workflow", [
    "MAG_REAL/scripts/r01_native_adapters.py", "MAG_REAL/scripts/executor_core.py",
    "MAG_REAL/scripts/r01_block.py", "scripts/check_r01_native_adapters.py", "scripts/check_r01_block.py",
], ["r01_native_", "r01_integration_", "r01_route_"])

commit("Connect the reviewed full-study loader and immutable 1214-step coordinator", [
    "MAG_REAL/scripts/full_study_executor.py", "MAG_REAL/scripts/full_study_release.py",
    "MAG_REAL/scripts/full_study_approval.py", "MAG_REAL/scripts/thesis.py",
    "scripts/check_full_study_executor.py", "scripts/check_full_study_release.py",
], ["full_study_executor_", "full_study_release_", "full_executor_"])

commit("Replace the main site with the full research route and clear instructions", [
    "MAG_REAL/scripts/webapp.py", "MAG_REAL/web/thesis.html", "MAG_REAL/web/thesis.js",
    "scripts/check_full_study_site.py", "scripts/check_full_study_ui.cjs", "README.md",
    "project/CURRENT_STATE.md", "project/PROJECT_CONTEXT.md", "project/TODO.md",
    "project/README_PROJECT_HISTORY.md", "project/FIRST_RUN.md", "project/PILOT_ROUTE_RU.md",
    "project/THIRD_PILOT_REVIEW.md", "project/RUN_FULL_STUDY_RU.md", "project/FULL_STUDY_DELIVERY_STATUS.md",
], ["full_study_site_", "full_study_ui_"])

commit("Package the research site update without starting the cancelled pilot", [
    "scripts/student_update_research.py", "scripts/check_student_update_research.py",
    "scripts/build_manifest.py", "MAG_REAL/scripts/extension.json", "SHA256SUMS",
    "logs/commit_research_release_20261228_c9b573d4.py",
], ["student_research_", "build_student_research_", "verify_research_delivery_",
    "research_delivery_", "research_shipped_", "full_study_manifest_"])

if git("status", "--porcelain", "--untracked-files=normal"):
    raise RuntimeError("Uncommitted files remain; release build blocked")
print("STATUS: PASS_LOCAL_COMMITS; SCIENTIFIC_LAUNCH: BLOCKED; NETWORK_WRITES: none")
