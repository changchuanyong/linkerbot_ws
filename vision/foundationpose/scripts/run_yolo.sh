#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -r "$root/var/env.sh" ]]; then
    source "$root/var/env.sh"
fi
tool_dir="$root/src/yolo_standalone"
python=${FDPOSE_PYTHON:-${CONDA_PREFIX:+$CONDA_PREFIX/bin/python}}
if [[ -z "$python" || ! -x "$python" || ! -d "${python%/*}/../conda-meta" ]]; then
  echo "Set FDPOSE_PYTHON in var/env.sh to the fdpose Conda Python, or activate that Conda environment." >&2
  exit 2
fi
unset PYTHONHOME
export PYTHONNOUSERSITE=1
export PYTHONPATH="$root/src/fdpose_perception"

if [[ -z ${ORBBEC_SERIAL:-} && -r "$root/var/camera.serial" ]]; then
  export ORBBEC_SERIAL="$(<"$root/var/camera.serial")"
fi

if [[ ${1:-} == --build-engine ]]; then
    shift
    exec "$python" -B "$tool_dir/build_tensorrt.py" "$@"
fi

for option in "$@"; do
    case "$option" in
        -h|--help|--list-cameras) exec "$python" -u -B "$tool_dir/detect.py" "$@" ;;
    esac
done
exec "$python" -B -m fdpose_perception.run_log --label yolo -- "$python" -u -B "$tool_dir/detect.py" "$@"
