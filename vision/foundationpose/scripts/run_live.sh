#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -r "$root/var/env.sh" ]]; then
  source "$root/var/env.sh"
fi
set +u
for setup in "${FDPOSE_ROS_SETUP:-}" "${FDPOSE_ORBBEC_SETUP:-}"; do
  if [[ -n "$setup" ]]; then
    source "$setup"
  fi
done
set -u

python=${FDPOSE_PYTHON:-${CONDA_PREFIX:+$CONDA_PREFIX/bin/python}}
if [[ -z "$python" || ! -x "$python" || ! -d "${python%/*}/../conda-meta" ]]; then
  echo "Set FDPOSE_PYTHON in var/env.sh to the fdpose Conda Python, or activate that Conda environment." >&2
  exit 2
fi
unset PYTHONHOME
export PYTHONNOUSERSITE=1
export PYTHONPATH="$root/src/fdpose_perception${PYTHONPATH:+:$PYTHONPATH}"

if [[ -z ${ORBBEC_SERIAL:-} && -r "$root/var/camera.serial" ]]; then
  export ORBBEC_SERIAL="$(<"$root/var/camera.serial")"
fi

module=fdpose_perception.launch_live
if [[ ${1:-} == --pose-only ]]; then
  module=fdpose_perception.live_pose
  shift
fi

for option in "$@"; do
  case "$option" in
    --help|-h|--check)
      exec "$python" -B -m "$module" "$@"
      ;;
  esac
done
exec "$python" -B -m fdpose_perception.run_log --label pose -- \
  "$python" -u -B -m "$module" "$@"
