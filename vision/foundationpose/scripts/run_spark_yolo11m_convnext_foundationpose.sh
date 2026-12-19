#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
workspace=$(cd -- "$root/../.." && pwd)
if [[ -r "$root/var/env.sh" ]]; then source "$root/var/env.sh"; fi

# Spark's unified environment contains TensorRT, CUDA PyTorch and the ROS/Python ABI.
python=${FDPOSE_PYTHON:-$workspace/.venvs/fdpose-unified/bin/python}
serial=${ORBBEC_SERIAL:-CP2C5630002S}
width=${ORBBEC_WIDTH:-848}
height=${ORBBEC_HEIGHT:-480}
ros_distro=${ROS_DISTRO:-jazzy}
classifier_threshold=${CLASSIFIER_THRESHOLD:-0.0}
yolo_confidence=${YOLO_CONFIDENCE:-0.45}
edge_margin=${EDGE_MARGIN:-64}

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
  --serial "$serial" --camera-namespace /gemini
  --output "$out/poses" --frames 0 "$@"
)
for option in "$@"; do
  case "$option" in
    -h|--help|--list-targets|--check) exec "$python" -u -B "${pose_args[@]}" ;;
  esac
done
"$python" -B "${pose_args[@]}" --check >/dev/null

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
  orbbec_setup=${FDPOSE_ORBBEC_SETUP:-$root/install/local_setup.bash}
  [[ -n "$orbbec_setup" && -r "$orbbec_setup" ]] || {
    echo "Orbbec ROS overlay setup not found; set FDPOSE_ORBBEC_SETUP." >&2
    exit 1
  }
  source "$orbbec_setup"
fi
if [[ "${orbbec_setup:-}" != "$root/install/local_setup.bash" && -r "$root/install/local_setup.bash" ]]; then
  source "$root/install/local_setup.bash"
fi
set -u
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-117}" \
       ROS_AUTOMATIC_DISCOVERY_RANGE="${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}" \
       MPLBACKEND=Agg
export PYTHONPATH="$root/src/fdpose_perception${PYTHONPATH:+:$PYTHONPATH}"
ros2 pkg prefix orbbec_camera >/dev/null || { echo "Orbbec ROS package not found" >&2; exit 1; }

mkdir -p "$root/var/log" "$out"

# Start the Gemini driver here so the camera and pose process use one controlled lifecycle.
setsid ros2 launch orbbec_camera gemini_330_series.launch.py \
  camera_name:=gemini serial_number:="$serial" \
  color_width:="$width" color_height:="$height" color_fps:=30 \
  depth_width:="$width" depth_height:="$height" depth_fps:=30 \
  depth_registration:=true align_mode:=SW enable_frame_sync:=true \
  frame_aggregate_mode:=full_frame enable_depth_scale:=true \
  enable_point_cloud:=false publish_tf:=false trigger_out_enabled:=false \
  >"$out/camera.log" 2>&1 &
camera_pid=$!
cleanup() { kill -TERM -- "-$camera_pid" 2>/dev/null || true; wait "$camera_pid" 2>/dev/null || true; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for _ in $(seq 1 45); do
  if timeout 6s ros2 service list --no-daemon --spin-time 2 2>/dev/null | grep -Fx /gemini/get_device_info >/dev/null; then break; fi
  sleep 1
done
ros2 service list --no-daemon --spin-time 2 | grep -Fx /gemini/get_device_info >/dev/null || { echo "Gemini ROS service not ready; see $out/camera.log" >&2; exit 1; }

# Keep the shell alive so EXIT also cleans up the camera if pose startup fails.
"$python" -u -B "${pose_args[@]}"
