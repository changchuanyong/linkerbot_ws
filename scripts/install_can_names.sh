#!/usr/bin/env bash
# Compatibility wrapper: CAN naming is now part of scripts/init_can.sh.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
exec bash "$ROOT/scripts/init_can.sh" "$@"
