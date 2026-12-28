#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source_root=${FDPOSE_SPARK_SOURCE_ROOT:-$root}
if [[ -r "$root/var/env.sh" ]]; then source "$root/var/env.sh"; fi

# Spark's unified environment contains TensorRT, CUDA PyTorch and the ROS/Python ABI.
python=${FDPOSE_PYTHON:-$HOME/robot_stack/envs/fdpose-unified/bin/python}
serial=${ORBBEC_SERIAL:-}
width=${ORBBEC_WIDTH:-848}
height=${ORBBEC_HEIGHT:-480}
ros_distro=${ROS_DISTRO:-jazzy}
classifier_threshold=${CLASSIFIER_THRESHOLD:-0.0}
yolo_confidence=${YOLO_CONFIDENCE:-0.60}
edge_margin=${EDGE_MARGIN:-64}
camera_mode=${FDPOSE_CAMERA_MODE:-auto}
requested_domain=${ROS_DOMAIN_ID:-}
camera_pid=""

# Child camera drivers live in a private process group. Bound cleanup so Ctrl+C
# also finishes when a driver does not shut down gracefully.
cleanup() {
  [[ -n "$camera_pid" ]] || return 0
  kill -TERM -- "-$camera_pid" 2>/dev/null || true
  for _ in {1..30}; do
    kill -0 -- "-$camera_pid" 2>/dev/null || break
    sleep 0.1
  done
  kill -KILL -- "-$camera_pid" 2>/dev/null || true
  wait "$camera_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Forward the same target/model arguments to both preflight and live mode.
export FDPOSE_ROOT="$root" FDPOSE_PART PYTHONNOUSERSITE=1
[[ -x "$python" ]] || { echo "FoundationPose Python not found: $python" >&2; exit 1; }
out=${FDPOSE_OUTPUT:-$root/var/export/spark-$(date +%Y%m%d-%H%M%S)}
pose_args=(
  "$root/src/fdpose_perception/fdpose_perception/live_pose.py"
  --weights "$root/models/yolo11m_reviewed_20261211_fp16.engine"
  --classifier "$root/models/convnext_zhongcai_3061_fp16.engine"
  --classifier-meta "$root/models/convnext_zhongcai_3061_fp16.json"
  --classifier-threshold "$classifier_threshold"
  --yolo-confidence "$yolo_confidence"
  --edge-margin "$edge_margin"
  --camera-namespace /gemini
  --output "$out/poses" --frames 0 "$@"
)
for option in "$@"; do
  case "$option" in
    -h|--help|--list-targets|--check)
      exec "$python" -u -B "${pose_args[@]}" --serial "${serial:-preflight}" ;;
  esac
done
printf '正在检查模型和目标参数…\n'
"$python" -B "${pose_args[@]}" --serial "${serial:-preflight}" --check
printf '正在加载 ROS 2 / Orbbec 环境…\n'

case "$ros_distro" in
  jazzy) ros_setup=/opt/ros/jazzy/setup.bash ;;
  humble) ros_setup=/opt/ros/humble/setup.bash ;;
  *) echo "Unsupported ROS_DISTRO=$ros_distro (use jazzy or humble)" >&2; exit 2 ;;
esac
[[ -r "$ros_setup" ]] || { echo "ROS setup not found: $ros_setup" >&2; exit 1; }
# ROS setup files use their own unset-variable assumptions.  Load them with
# nounset temporarily disabled, then restore strict shell checking.
set +u
source "$ros_setup"
if [[ "$ros_distro" == jazzy ]]; then
  orbbec_setup=${FDPOSE_ORBBEC_SETUP:-}
  if [[ -z "$orbbec_setup" && -r "$root/.runtime/orbbec-jazzy-setup.bash" ]]; then
    orbbec_setup="$root/.runtime/orbbec-jazzy-setup.bash"
  fi
  if [[ -z "$orbbec_setup" && -r "$source_root/.runtime/orbbec-jazzy-setup.bash" ]]; then
    orbbec_setup="$source_root/.runtime/orbbec-jazzy-setup.bash"
  fi
  [[ -n "$orbbec_setup" && -r "$orbbec_setup" ]] || {
    echo "Orbbec ROS overlay setup not found; expected $root/.runtime/orbbec-jazzy-setup.bash or set FDPOSE_ORBBEC_SETUP." >&2
    exit 1
  }
  source "$orbbec_setup"
fi
[[ ! -r "$root/install/local_setup.bash" ]] || source "$root/install/local_setup.bash"
set -u
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-117}" \
       ROS_AUTOMATIC_DISCOVERY_RANGE="${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}" \
       MPLBACKEND=Agg
ros_py=/opt/ros/$ros_distro/lib/python3.12/site-packages
export PYTHONPATH="$ros_py:$root/src/fdpose_perception${PYTHONPATH:+:$PYTHONPATH}"
ros2 pkg prefix orbbec_camera >/dev/null || { echo "Orbbec ROS package not found" >&2; exit 1; }

mkdir -p "$root/var/log" "$out"
printf '项目目录 %s\n本次日志 %s\n' "$root" "$out"
case "$camera_mode" in
  auto|existing|start) ;;
  *) echo "FDPOSE_CAMERA_MODE must be auto, existing or start" >&2; exit 2 ;;
esac

# Query actual device identity rather than assuming a ROS graph entry is ready.
probe_camera() {
  local probe_domain=$1
  local probe_status=0
  ROS_DOMAIN_ID="$probe_domain" timeout --kill-after=1s 5s \
    "$python" -u -B -m fdpose_perception.camera_probe --serial "$serial" \
    >"$out/camera-probe.log" 2>&1 || probe_status=$?
  case "$probe_status" in
    0|2|124|137) ;;
    *)
      echo "相机探测失败，详情见 $out/camera-probe.log" >&2
      cat "$out/camera-probe.log" >&2
      exit 1
      ;;
  esac
  return "$probe_status"
}

# Without ORBBEC_SERIAL, pick the only connected Gemini 335L/336L.
discover_serial() {
  "$python" - 2>"$out/camera-discover.log" <<'PY' | tail -n 1
import sys

import pyorbbecsdk as ob

ob.Context.set_logger_to_file(ob.OBLogLevel.NONE, "")
context = ob.Context()
devices = context.query_devices()
supported = []
for index in range(devices.get_count()):
    info = devices.get_device_by_index(index).get_device_info()
    name = info.get_name()
    if "gemini" in name.lower() and name.upper().split()[-1] in ("335L", "336L"):
        supported.append((name, info.get_serial_number()))
if len(supported) != 1:
    print(f"expected one Gemini 335L/336L, found {supported}", file=sys.stderr)
    raise SystemExit(1)
print(supported[0][1])
PY
}

if [[ -z "$serial" ]]; then
  printf '正在查找已连接的 Gemini 335L/336L…\n'
  if ! serial=$(discover_serial) || [[ -z "$serial" ]]; then
    echo "未找到可用的 Gemini 335L/336L 相机；请设置 ORBBEC_SERIAL。" >&2
    cat "$out/camera-discover.log" >&2
    exit 1
  fi
  printf '使用相机序列号 %s\n' "$serial"
fi

existing_domain=""
if [[ "$camera_mode" != start ]]; then
  domains=("$ROS_DOMAIN_ID")
  if [[ -z "$requested_domain" && "$ROS_DOMAIN_ID" != 0 ]]; then domains+=(0); fi
  for candidate_domain in "${domains[@]}"; do
    printf '检查已有 Gemini 驱动，ROS_DOMAIN_ID=%s…\n' "$candidate_domain"
    if probe_camera "$candidate_domain"; then
      existing_domain="$candidate_domain"
      break
    fi
  done
fi

if [[ -n "$existing_domain" ]]; then
  export ROS_DOMAIN_ID="$existing_domain"
  printf '接入已有相机驱动，ROS_DOMAIN_ID=%s，相机分辨率沿用现有数据流。\n' "$ROS_DOMAIN_ID"
  cat "$out/camera-probe.log"
else
  if [[ "$camera_mode" == existing ]]; then
    echo "未找到目标相机服务，请设置现有驱动的 ROS_DOMAIN_ID。" >&2
    exit 1
  fi
  printf '启动 Gemini %s，%s×%s @ 30 FPS，ROS_DOMAIN_ID=%s…\n' \
    "$serial" "$width" "$height" "$ROS_DOMAIN_ID"
  setsid ros2 launch orbbec_camera gemini_330_series.launch.py \
    camera_name:=gemini serial_number:="$serial" \
    color_width:="$width" color_height:="$height" color_fps:=30 \
    depth_width:="$width" depth_height:="$height" depth_fps:=30 \
    depth_registration:=true align_mode:=SW enable_frame_sync:=true \
    frame_aggregate_mode:=full_frame enable_depth_scale:=true \
    enable_point_cloud:=false publish_tf:=false trigger_out_enabled:=false \
    >"$out/camera.log" 2>&1 &
  camera_pid=$!
  ready=false
  deadline=$((SECONDS + 30))
  while ((SECONDS < deadline)); do
    printf '等待相机设备服务，日志 %s/camera.log…\n' "$out"
    if probe_camera "$ROS_DOMAIN_ID"; then ready=true; break; fi
    if ! kill -0 "$camera_pid" 2>/dev/null || grep -q 'uvc_open failed' "$out/camera.log"; then
      echo "相机启动失败。请检查占用进程、USB 和 ROS_DOMAIN_ID。" >&2
      tail -20 "$out/camera.log" >&2
      exit 1
    fi
    sleep 0.5
  done
  if [[ "$ready" != true ]]; then
    echo "等待相机超时，详情见 $out/camera.log" >&2
    tail -20 "$out/camera.log" >&2
    exit 1
  fi
fi

pose_args+=(--serial "$serial")

printf '正在读取 RGB-D 并加载 YOLO / ConvNeXt / FoundationPose…\n'
printf '程序输出将同步显示并保存在 %s/var/log/。按 Ctrl+C 退出。\n' "$root"
# The existing log supervisor forwards terminal signals to its child process group.
"$python" -u -B -m fdpose_perception.run_log --label pose -- \
  "$python" -u -B "${pose_args[@]}"
