#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/../MAG_Handoff/scripts/start_mag.sh" "$@"
