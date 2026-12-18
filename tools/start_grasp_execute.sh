#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "$WORKSPACE"

# ROS 2 and the Orbbec/Gemini overlay used by grasp_camera.py.
source /opt/ros/jazzy/setup.bash
ORBBEC_SETUP="$HOME/robot_stack/sources/fdpose_dn110/.runtime/orbbec-jazzy-setup.bash"
if [[ -f "$ORBBEC_SETUP" ]]; then
    source "$ORBBEC_SETUP"
else
    echo "[start] missing Orbbec setup: $ORBBEC_SETUP" >&2
    exit 1
fi

export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
ulimit -c 0

PYTHON="$HOME/.venvs/linkerbot-arm-jazzy/bin/python"
if [[ ! -x "$PYTHON" ]]; then
    echo "[start] Python venv not found: $PYTHON" >&2
    exit 1
fi

exec "$PYTHON" -u "$WORKSPACE/tools/grasp_pipe.py" \
    --perception rgbd-fast \
    --camera-name gemini \
    --camera-frame gemini_color_optical_frame \
    --can can1 \
    --side left \
    --hand-can can2 \
    --conveyor-axis y \
    --conveyor-direction 1 \
    --motion-observation-interval 0.15 \
    --max-cross-axis-speed-mm-s 8 \
    --intercept-palm-xy 0.36 0.44 0.04 0.16 \
    --intercept-max-time 20 \
    --candidate-selection diverse \
    --candidate-limit 10 \
    --ik-shortlist-size 8 \
    --show-palm-preview \
    --execute \
    "$@"
