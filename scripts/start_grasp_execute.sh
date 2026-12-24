#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "$WORKSPACE"

# ROS 2 and the Orbbec/Gemini overlay used by grasp_camera.py.
source "${FDPOSE_ROS_SETUP:-/opt/ros/jazzy/setup.bash}"
ORBBEC_SETUP="${FDPOSE_ORBBEC_SETUP:-$WORKSPACE/vision/foundationpose/install/local_setup.bash}"
if [[ -f "$ORBBEC_SETUP" ]]; then
    source "$ORBBEC_SETUP"
else
    echo "[start] missing Orbbec setup: $ORBBEC_SETUP" >&2
    exit 1
fi

# The RGB-D palm-pose preview is an interactive OpenCV/Qt window.  Do not
# force QT_QPA_PLATFORM=offscreen here: that silently creates a hidden window
# and makes the operator wait forever for a preview that cannot be seen.
unset QT_QPA_PLATFORM
if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
    echo "[start] 未检测到 DISPLAY/WAYLAND_DISPLAY；无法显示 RGB-D palm pose 预览窗口" >&2
    exit 1
fi
export LINKERBOT_GRASP_ROS_READY=1
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
ulimit -c 0

PYTHON="${A7_PY:-$WORKSPACE/.venvs/linkerbot-arm-jazzy/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
    echo "[start] Python venv not found: $PYTHON" >&2
    exit 1
fi

exec "$PYTHON" -u "$WORKSPACE/tools/grasp_pipe.py" \
    --perception rgbd-fast \
    --camera-name gemini \
    --camera-frame gemini_color_optical_frame \
    --can can_left_arm \
    --side left \
    --hand-can can_left_hand \
    --conveyor-axis y \
    --conveyor-direction 1 \
    --motion-observation-interval 0.15 \
    --max-cross-axis-speed-mm-s 8 \
    --intercept-palm-xy 0.36 0.44 0.04 0.16 \
    --intercept-max-time 20 \
    --candidate-selection diverse \
    --candidate-limit 10 \
    --ik-shortlist-size 8 \
    --velocity 0.3 \
    --acceleration 2.0 \
    --show-palm-preview \
    --execute \
    "$@"
