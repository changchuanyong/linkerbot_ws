#!/bin/bash
set -e
cd ~/linkerbot_ws
source /opt/ros/jazzy/setup.bash
export QT_QPA_PLATFORM=offscreen PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ulimit -c 0
exec "$HOME/.venvs/linkerbot-arm-jazzy/bin/python" -u /tmp/run_grasp_execute.py
