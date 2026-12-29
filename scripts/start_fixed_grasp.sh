#!/usr/bin/env bash
# Fixed-station (static) grasp launcher: starts the read-only pose bridge,
# waits for its target topic, then runs preflight (default) or one supervised
# grasp cycle (--execute). Vision (/fdpose/pose) must already be running:
#   bash scripts/run_foundationpose.sh --ros-pose-topic /fdpose/pose
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "$WORKSPACE"

source "${FDPOSE_ROS_SETUP:-/opt/ros/jazzy/setup.bash}"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
ulimit -c 0

PYTHON="${A7_PY:-$WORKSPACE/.venvs/linkerbot-arm-jazzy/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
    echo "[fixed] Python venv not found: $PYTHON" >&2
    exit 1
fi
export PYTHONPATH="$WORKSPACE/src:$WORKSPACE/src/pipe_sorting:$WORKSPACE/third_party/linkerbot-arm-python/src:$WORKSPACE/third_party/linkerbot-hand-python/src:$WORKSPACE/third_party/linkerbot-transport/src${PYTHONPATH:+:$PYTHONPATH}"

CONFIG="${FIXED_GRASP_CONFIG:-config/local/grasp.json}"
if [[ ! -f "$CONFIG" ]]; then
    echo "[fixed] 缺少配置: $CONFIG（见 src/pipe_sorting/README.md 快速上手）" >&2
    exit 1
fi
mkdir -p "$WORKSPACE/log"
BRIDGE_PARAMS="$("$PYTHON" - "$CONFIG" <<'PY'
import json, sys
from datetime import datetime
from pathlib import Path

profile = json.load(open(sys.argv[1], encoding="utf-8"))
if profile.get("stationary_fixture_validated") is not True:
    sys.exit("[fixed] stationary_fixture_validated 不为 true；完成现场核验后再运行")
bridge = profile.get("bridge")
if not isinstance(bridge, dict):
    sys.exit("[fixed] 配置缺少 bridge 节（位姿桥参数，见 grasp.example.json）")
declared = {
    "pose_topic", "candidate_topic", "target_topic", "status_topic",
    "base_frame", "expected_camera_frame", "base_from_camera", "target_from_tcp",
    "calibration_validated", "max_pose_age_sec", "future_stamp_tolerance_sec",
    "arm_ik_precheck", "can_interface", "arm_tcp_offset_m",
    "max_joint_delta_rad", "max_feedback_age_sec", "ik_check_rate_hz",
}
unknown = sorted(set(bridge) - declared)
if unknown:
    sys.exit(f"[fixed] bridge 节含未声明参数: {', '.join(unknown)}")
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
path = Path("log") / f"pose_bridge_params_{stamp}.yaml"
lines = ["/**:", "  ros__parameters:"]
lines += [f"    {key}: {json.dumps(value)}" for key, value in bridge.items()]
path.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(path)
PY
)"

if ! ros2 topic list 2>/dev/null | grep -q '^/fdpose/pose$'; then
    echo "[fixed] 未检测到 /fdpose/pose；先运行 bash scripts/run_foundationpose.sh --ros-pose-topic /fdpose/pose" >&2
    exit 1
fi

BRIDGE_LOG="$WORKSPACE/log/pose_bridge_$(date +%Y%m%d_%H%M%S).log"
"$PYTHON" -u -m pipe_sorting.pose_bridge --ros-args --params-file "$BRIDGE_PARAMS" \
    >"$BRIDGE_LOG" 2>&1 &
BRIDGE_PID=$!
trap 'kill "$BRIDGE_PID" 2>/dev/null || true; wait "$BRIDGE_PID" 2>/dev/null || true' EXIT
echo "[fixed] 位姿桥已启动 (pid $BRIDGE_PID)，日志: $BRIDGE_LOG"

ready=0
for _ in $(seq 1 40); do
    if ! kill -0 "$BRIDGE_PID" 2>/dev/null; then
        echo "[fixed] 位姿桥提前退出，查看日志: $BRIDGE_LOG" >&2
        exit 1
    fi
    if ros2 topic list 2>/dev/null | grep -q '^/pipe_sorting/target_base$'; then
        ready=1
        break
    fi
    sleep 0.5
done
if [[ "$ready" -ne 1 ]]; then
    echo "[fixed] 等待 /pipe_sorting/target_base 超时；查看日志: $BRIDGE_LOG" >&2
    exit 1
fi

echo "[fixed] 目标话题就绪；运行抓取（默认预检，--execute 执行一次监护抓取）"
"$PYTHON" -u -m pipe_sorting.grasp hardware --config "$CONFIG" "$@"