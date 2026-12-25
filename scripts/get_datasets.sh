#!/usr/bin/env bash
set -euo pipefail
dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$dir/python_mag.sh"
select_mag_python
exec "$MAG_BIN" -I -B -u "$dir/mag_data.py" "$@"
