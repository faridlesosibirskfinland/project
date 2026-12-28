#!/bin/bash
# Run through scripts/log_task.sh from the repository root.
set -euo pipefail
test "$(git rev-parse HEAD)" = "8a9a21cff2abce93b1927731f6b8fffd9c1392c5"
git diff --cached --quiet
git diff --check
test -z "$(git diff --name-only -- MAG_REAL checked/scope.json)"
git add -- SHA256SUMS project/CURRENT_STATE.md project/PROJECT_CONTEXT.md \
  project/R01_EXECUTION_UPDATE.md project/R01_WINDOWS_SQLITE_FIX.md \
  project/README_PROJECT_HISTORY.md project/TODO.md scripts/build_manifest.py \
  scripts/check_r01_catalog_integration.py scripts/name_owner_handoff.py
git add -f -- \
  logs/commit_r01_sqlite_fix_20261228.sh \
  logs/package_r01_sqlite_fix_20261228.py \
  logs/audit_native_r01_4948899_20261228_671a5cb9.py \
  logs/review_catalog_connection_lifetime_20261228_c9b46da1.py \
  logs/native_r01_4948899_20261228/r01_boot_20261228_153429_f78838f0ef66442baf3b501fa3ca2130.log \
  logs/native_r01_4948899_20261228/r01_windows_20261228T083429Z_ca92e44a.log \
  logs/native_r01_4948899_20261228/r01_windows_20261228T083429Z_ca92e44a.json \
  logs/native_r01_4948899_20261228/r01_windows_20261228T083429Z_ca92e44a.zip \
  logs/native_r01_4948899_audit_20261228T084323Z_9cf098f7.json \
  logs/native_r01_4948899_audit_20261228T084323Z_9cf098f7.md \
  logs/native_r01_4948899_audit_20261228_114323_3GGGGv.log \
  logs/r01_native_delivery_remote_20261228_114017_0fJY9G.log \
  logs/r01_windows_sqlite_fix_targeted_20261228_114016_p9srQo.log \
  logs/r01_sqlite_lifetime_published_20261228_114141_e6DAI5.log \
  logs/r01_sqlite_lifetime_fixed_20261228_114147_1akSgC.log \
  logs/r01_sqlite_lifetime_published_20261228T084144Z_25b77025.json \
  logs/r01_sqlite_lifetime_current_20261228T084150Z_9d479df5.json \
  logs/r01_sqlite_lifetime_independent_review_20261228T084244Z_95246919.json \
  logs/r01_sqlite_lifetime_independent_review_20261228T084244Z_95246919.md \
  logs/r01_sqlite_lifetime_independent_review_20261228_114243_tHHtMq.log \
  logs/r01_sqlite_fix_existing_student_entry_20261228_114343_J39ev0.log \
  logs/r01_sqlite_fix_manifest_20261228_114330_vSZKAz.log \
  logs/r01_sqlite_fix_manifest_final_20261228_114626_WXTOAl.log \
  logs/r01_sqlite_fix_manifest_release_20261228_114655_rCvJDM.log
# Native evidence retains its original CRLF and trailing spaces byte-for-byte.
git diff --cached --check -- . ':(exclude)logs/native_r01_4948899_20261228/**'
git diff --cached --stat
git commit -m "Fix explicit SQLite closure in Windows R01 acceptance test"
git status --short
git rev-parse HEAD
