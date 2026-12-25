#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ -n ${MAG_PYTHON:-} ]]; then
    candidates=("$MAG_PYTHON")
else
    candidates=(.venv/bin/python python3 /usr/bin/python3 python3.13 python3.12 python3.11)
fi
for py in "${candidates[@]}"; do
    if "$py" -I -B -c 'import sys,importlib.util as u;sys.exit(not(sys.version_info>=(3,11) and all(u.find_spec(n) for n in ("torch","scipy","numpy","lightgbm","pyarrow"))))' 2>/dev/null; then
        exec "$py" -I -X utf8 -B -u scripts/start_mag.py "$@"
    fi
done
exec bash scripts/log_task.sh start_mag bash -c 'echo "Set MAG_PYTHON to Python 3.11+ with numpy scipy torch lightgbm pyarrow" >&2; exit 1'
