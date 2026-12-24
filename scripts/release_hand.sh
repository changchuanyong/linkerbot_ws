#!/usr/bin/env bash
set -eo pipefail

# 安全松开左手 O6，不移动 A7。默认所有关节张开到 100%，速度 5。
# 用法：
#   scripts/release_hand.sh              # 张开左手（会要求按 Enter 确认）
#   scripts/release_hand.sh --dry-run    # 只读当前角度，不发送动作
#   scripts/release_hand.sh --side right --channel can_right_hand --speed 20

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "$WORKSPACE"

usage() {
    cat <<'USAGE'
用法: scripts/release_hand.sh [--dry-run] [hand_close.py 参数...]

默认执行：
  --channel can_left_hand
  --side left
  --target-percent 100 100 100 100 100 100
  --speed 5
  --timeout 60
  --execute

注意：
  - 本脚本只张开 O6 手，不会移动或关闭 A7 机械臂。
  - 松开前请先可靠支撑/接住管道。
  - 如果 grasp_pipe.py 正在 [hold] 提示符，不要先输入 release；
    release 只会允许关闭机械臂使能，不会张开手。
USAGE
}

DRY_RUN=0
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run|--check)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

PYTHON="${A7_PY:-$WORKSPACE/.venvs/linkerbot-arm-jazzy/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
    echo "[release_hand] Python venv not found: $PYTHON" >&2
    exit 1
fi

if [[ "$DRY_RUN" -eq 0 ]]; then
    echo "[SAFETY] 即将张开 O6 左手；不会移动 A7。"
    echo "[SAFETY] 请先可靠支撑/接住管道，并确认手指周围没有夹入物。"
fi

CMD=(
    "$PYTHON" -u "$WORKSPACE/tools/hardware/hand_close.py"
    --channel can_left_hand
    --side left
    --target-percent 100 100 100 100 100 100
    --speed 5
    --timeout 60
)
if [[ "$DRY_RUN" -eq 0 ]]; then
    CMD+=(--execute)
fi
CMD+=("${EXTRA_ARGS[@]}")

exec "${CMD[@]}"
