#!/usr/bin/env bash
# Fast-RUA on the LinkerBot left A7 + O6 left hand + Orbbec Gemini (head only).
# Deployed into third_party/Fast-RUA by tools/deploy_fastrua.py; sources the
# upstream _common.sh unmodified.
#
# By default READ-ONLY (Stage A check; no robot motion, no model server needed):
#   ROBOT_CONFIG=harness/config/linkerbot_a7.local.json \
#     bash examples/eval/eval_linkerbot_a7.sh
#
# Stage B/C scripted cells (read-only or micro-motion):
#   ALLOW_MOTION=1 ROBOT_CONFIG=... bash examples/eval/eval_linkerbot_a7.sh \
#     --script harness/src/rua_harness/real/linkerbot_a7/smoke_motion.py --allow-motion --manual-stop
#
# Stage D — Mode A one-click live (auto-starts SAM3 + vLLM + gateway):
#   ALLOW_MOTION=1 MODEL_PATH=./checkpoints/Fast-RUA-9B-SFT SPEC_METHOD=none \
#   SAM3_CHECKPOINT_PATH=/path/to/sam3.pt ROBOT_CONFIG=... \
#   TASK="Pick up the DN110 pipe fitting and place it into the tray." \
#     bash examples/eval/eval_linkerbot_a7.sh
#
# Mode B — split client/server (GPU host elsewhere; see connect_remote_server.sh):
#   ALLOW_MOTION=1 ROBOT_CONFIG=... API_BASE=http://127.0.0.1:48710/v1 \
#   SAM3_URL=http://127.0.0.1:18300 TASK="..." bash examples/eval/eval_linkerbot_a7.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
HARNESS=$ROOT/harness
# shellcheck source=_common.sh
source "$ROOT/examples/eval/_common.sh"
load_harness_env
PYTHON=${RUA_HARNESS_PYTHON:-python3}

ROBOT_CONFIG=${ROBOT_CONFIG:-$HARNESS/config/linkerbot_a7.local.json}
SETTINGS_CONFIG=${SETTINGS_CONFIG:-$HARNESS/config/linkerbot_a7.settings.local.json}
ALLOW_MOTION=${ALLOW_MOTION:-0}
TASK=${TASK:-}
OUT_DIR=${OUT_DIR:-$ROOT/runs/eval_linkerbot_a7}

export OPENAI_API_KEY=${OPENAI_API_KEY:-dummy}
export PYTHONPATH="$HARNESS/src${PYTHONPATH:+:$PYTHONPATH}"
export NO_PROXY=${NO_PROXY:-*}
export no_proxy=${no_proxy:-*}
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-117}

if [[ ! -f "$ROBOT_CONFIG" ]]; then
  echo "Missing robot config: $ROBOT_CONFIG" >&2
  echo "Generate it with tools/make_fastrua_config.py from the workspace root first." >&2
  exit 2
fi

if [[ "$ALLOW_MOTION" != "1" ]]; then
  echo "[eval_linkerbot_a7] Running READ-ONLY check (set ALLOW_MOTION=1 for live robot motion)."
  # --manual-stop installs the signal handler even read-only: without it a
  # SIGINT kills the wrapper bash while python keeps running orphaned.
  "$PYTHON" -u -m rua_harness.real.linkerbot_a7 \
    --robot-config "$ROBOT_CONFIG" \
    --manual-stop \
    --check "$@"
  exit $?
fi

if [[ ! -f "$SETTINGS_CONFIG" ]]; then
  SETTINGS_CONFIG=$HARNESS/config/linkerbot_a7.settings.example.json
fi

: "${TASK:?Set TASK to the natural-language instruction for the LinkerBot rig}"

VLLM_GPUS=${VLLM_GPUS:-0}
TEMPERATURE=${TEMPERATURE:-0.35}
TOP_P=${TOP_P:-0.9}

# Local backend launcher: same shape as _common.sh's start_eval_backend_if_needed,
# but passes --attention-backend (default TRITON_ATTN). On DGX Spark the driver's
# CUDA 13.0 cannot load the wheel's prebuilt FA2/FA4 PTX (cudaErrorUnsupportedPtxVersion);
# Triton JIT attention works. Upstream serve_vllm.sh has no env hook for extra args,
# so the launcher lives here instead of modifying the pristine upstream serving/.
start_linkerbot_backend() {
  SERVED_NAME=${SERVED_NAME:-fast-rua-9b-sft}
  VLLM_PORT=${VLLM_PORT:-18080}
  GW_PORT=${GW_PORT:-48710}
  SAM3_PORT=${SAM3_PORT:-18300}
  SAM3_URL=${SAM3_URL:-http://127.0.0.1:${SAM3_PORT}}
  API_BASE=${API_BASE:-http://127.0.0.1:${GW_PORT}/v1}
  MODEL=${MODEL:-$SERVED_NAME}
  if [[ -z "${MODEL_PATH:-}" ]]; then
    return 0  # Mode B: services already running elsewhere
  fi
  local serve_py=${PYTHON_BIN:-python3}
  local log_dir=${SERVER_LOG_DIR:-$OUT_DIR/server_logs}
  mkdir -p "$log_dir"
  _EVAL_SERVER_PIDS=()
  trap _eval_cleanup EXIT INT TERM

  if ! _http_ready "${SAM3_URL}/health"; then
    if [[ -n "${SAM3_CHECKPOINT_PATH:-}" ]]; then
      echo "[eval_linkerbot] Starting SAM3 on port ${SAM3_PORT}..."
      SAM3_CHECKPOINT_PATH="$SAM3_CHECKPOINT_PATH" \
        bash "$ROOT/harness/scripts/sam3_service.sh" start "${SAM3_GPU:-0}" "$SAM3_PORT"
    else
      echo "[eval_linkerbot] Warning: SAM3 not healthy and SAM3_CHECKPOINT_PATH unset." >&2
    fi
  fi

  echo "[eval_linkerbot] Starting vLLM (${SERVED_NAME}, attention=${ATTENTION_BACKEND:-TRITON_ATTN})..."
  CUDA_VISIBLE_DEVICES="$VLLM_GPUS" \
  MODEL_PATH="$MODEL_PATH" SERVED_NAME="$SERVED_NAME" PORT="$VLLM_PORT" \
  SPEC_METHOD="${SPEC_METHOD:-none}" GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.8}" \
  TEMPERATURE="$TEMPERATURE" TOP_P="$TOP_P" PYTHON_BIN="$serve_py" \
    bash "$ROOT/serving/serve_vllm.sh" --attention-backend "${ATTENTION_BACKEND:-TRITON_ATTN}" \
    > "$log_dir/vllm.log" 2>&1 &
  _EVAL_SERVER_PIDS+=($!)
  local vllm_pid=$!
  "$serve_py" - "$VLLM_PORT" "$vllm_pid" <<'PY'
import os, sys, time, urllib.request
port, pid = int(sys.argv[1]), int(sys.argv[2])
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
t0 = time.time()
while time.time() - t0 < 600:
    try:
        os.kill(pid, 0)
    except OSError:
        sys.exit(f"[eval] vLLM process (pid={pid}) exited early; check vllm.log")
    try:
        with opener.open(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
            if r.status == 200:
                print(f"[eval] vLLM ready in {time.time() - t0:.1f}s")
                sys.exit(0)
    except Exception:
        pass
    time.sleep(2)
sys.exit("[eval] Timed out waiting for vLLM")
PY

  echo "[eval_linkerbot] Starting gateway on port ${GW_PORT}..."
  "$serve_py" -u "$ROOT/serving/local_gateway.py" \
    --port "$GW_PORT" --model "$SERVED_NAME" \
    --upstream "http://127.0.0.1:${VLLM_PORT}/v1/chat/completions" \
    --records-dir "$log_dir/gateway_records" \
    --temperature "$TEMPERATURE" --top-p "$TOP_P" \
    > "$log_dir/gateway.log" 2>&1 &
  _EVAL_SERVER_PIDS+=($!)
  local gw_pid=$!
  "$serve_py" - "$GW_PORT" "$gw_pid" <<'PY'
import os, sys, time, urllib.request
port, pid = int(sys.argv[1]), int(sys.argv[2])
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
t0 = time.time()
while time.time() - t0 < 60:
    try:
        os.kill(pid, 0)
    except OSError:
        sys.exit(f"[eval] Gateway process (pid={pid}) exited early; check gateway.log")
    try:
        with opener.open(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            if r.status == 200:
                sys.exit(0)
    except Exception:
        pass
    time.sleep(1)
sys.exit("[eval] Timed out waiting for local_gateway.py")
PY
  API_BASE="http://127.0.0.1:${GW_PORT}/v1"
  MODEL="$SERVED_NAME"
}
start_linkerbot_backend

export RUA_HARNESS_API_BASE="$API_BASE"
export RUA_HARNESS_MODEL="$MODEL"
export RUA_HARNESS_SAM3_URL="$SAM3_URL"

CMD=(
  "$PYTHON" -u -m rua_harness.real.linkerbot_a7
  --allow-motion
  --manual-stop
  --robot-config "$ROBOT_CONFIG"
  --config "$SETTINGS_CONFIG"
  --task "$TASK"
)

"${CMD[@]}" "$@"