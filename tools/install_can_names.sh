#!/usr/bin/env bash
# Compatibility wrapper: CAN naming is now part of tools/init_can.sh.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
exec bash "$ROOT/tools/init_can.sh" "$@"
