#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p logs
task=mag_web
main=app/server.py
if [[ ${1:-} == --check ]]; then task=mag_check; main=tests/verify.py; shift; fi
log=$(mktemp "logs/${task}_$(date +%Y%m%d_%H%M%S)_XXXXXXXX.log")
trap ':' INT
(
set -eu
trap - INT
trap 'rc=$?; state=PASS; if ((rc)); then state=ERROR; fi; echo "END=$(date -Is) STATUS=$state EXIT=$rc"' EXIT
echo "TASK=$task START=$(date -Is) LOG=$log"
source scripts/python_mag.sh
select_mag_python
"$MAG_BIN" -I -B -c 'import sys; print("PYTHON",sys.version.split()[0],sys.executable)'
unset PYTHONOPTIMIZE
"$MAG_BIN" -E -s -B -u "$main" "$@"
) 2>&1 | (trap '' INT; exec tee -a "$log")
