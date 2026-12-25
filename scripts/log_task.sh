#!/bin/bash
set -euo pipefail
mkdir -p logs
tag="$1"; shift
log=$(mktemp "logs/${tag}_$(date +%Y%m%d_%H%M%S)_XXXXXX.log")
(
  set -e
  echo "TASK=$tag START=$(date -Iseconds) LOG=$log"
  trap 'rc=$?; s=PASS; if [ "$rc" -ne 0 ];then s=FAILED; fi; echo END=$(date -Iseconds) STATUS=$s EXIT=$rc' EXIT
  "$@"
) 2>&1 | tee -a "$log"
