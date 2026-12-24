#!/usr/bin/env bash
# Import known-good, same-machine runtimes. No device access or system installs.
set -eo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"

if [[ $# != 4 ]]; then
    echo "Usage: bash scripts/prepare_spark_runtime.sh ARM_VENV MUJOCO_VENV VISION_CONDA ORBBEC_OVERLAY" >&2
    exit 2
fi
[[ $(uname -m) == aarch64 && -r /opt/ros/jazzy/setup.bash ]] || {
    echo "This import requires ARM64 and ROS 2 Jazzy" >&2
    exit 1
}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p .venvs

import_venv() {
    local src=$1 dst=$2 options=()
    if [[ -e "$dst" ]]; then
        [[ -x "$dst/bin/python" && -f "$dst/.import-complete" ]] || {
            echo "Not overwriting existing environment: $dst" >&2
            return 1
        }
        return
    fi
    [[ -f "$src/pyvenv.cfg" && -d "$src/lib/python3.12/site-packages" ]] || {
        echo "Expected Python 3.12 venv: $src" >&2
        return 1
    }
    if grep -q '^include-system-site-packages = true' "$src/pyvenv.cfg"; then
        options+=(--system-site-packages)
    fi
    /usr/bin/python3 -m venv --without-pip "${options[@]}" "$dst"
    # Keep the new interpreter, activation scripts and pyvenv.cfg. Recreate console
    # entry points against this interpreter, never execute scripts from the donor.
    rsync -a --exclude='__pycache__' --exclude='__editable__*' --exclude='linkerbot_*.dist-info' \
        "$src/lib/python3.12/site-packages/" "$dst/lib/python3.12/site-packages/"
    "$dst/bin/python" - <<'PY'
from importlib.metadata import distributions
from pathlib import Path
from pip._vendor.distlib.scripts import ScriptMaker
import sys

dest = Path(sys.prefix) / "bin"
maker = ScriptMaker(None, str(dest))
maker.variants = {""}
for package in distributions(path=[str(Path(sys.prefix) / "lib/python3.12/site-packages")]):
    for ep in package.entry_points:
        if ep.group == "console_scripts":
            maker.make(f"{ep.name} = {ep.value}")
PY
    if [[ "$dst" == */linkerbot-arm-jazzy ]]; then
        "$dst/bin/python" -m pip install --no-index --no-build-isolation --no-deps \
            -e ./third_party/linkerbot-transport -e ./third_party/linkerbot-arm-python \
            -e ./third_party/linkerbot-hand-python
    fi
    touch "$dst/.import-complete"
}

import_venv "$1" "$root/.venvs/linkerbot-arm-jazzy"
import_venv "$2" "$root/.venvs/linkerbot-mujoco"
vision="$root/.venvs/fdpose-unified"
if [[ ! -e "$vision" ]]; then
    "${CONDA_EXE:-conda}" create --offline --copy -y --clone "$3" -p "$vision"
fi
[[ -x "$vision/bin/python" && -d "$vision/conda-meta" ]] || exit 1
# Reuse the internal torch and PyYAML after the simulator's own packages.
pth="$root/.venvs/linkerbot-mujoco/lib/python3.12/site-packages/workspace-vision.pth"
if [[ ! -e "$pth" ]]; then
    printf '%s\n' '../../../../fdpose-unified/lib/python3.12/site-packages' > "$pth"
fi

install="$root/vision/foundationpose/install"
if [[ ! -e "$install" ]]; then
    [[ -r "$4/opt/ros/jazzy/share/orbbec_camera/launch/gemini_330_series.launch.py" ]] || {
        echo "Expected extracted Orbbec Jazzy binary overlay: $4" >&2
        exit 1
    }
    mkdir "$install"
    rsync -a --exclude='__pycache__' "$4/" "$install/"
    cat >"$install/local_setup.bash" <<'SETUP'
_overlay="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
_prefix="$_overlay/opt/ros/jazzy"
export AMENT_PREFIX_PATH="$_prefix${AMENT_PREFIX_PATH:+:$AMENT_PREFIX_PATH}"
export LD_LIBRARY_PATH="$_prefix/lib:$_overlay/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$_prefix/lib/python3.12/site-packages:$_overlay/usr/lib/python3/dist-packages${PYTHONPATH:+:$PYTHONPATH}"
unset _prefix _overlay
SETUP
fi
[[ -r "$install/local_setup.bash" ]] || { echo "Incomplete overlay: $install" >&2; exit 1; }
echo "Workspace runtimes ready for offline validation: $root"
