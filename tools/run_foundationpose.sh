#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
# The workspace grasp library is for DN110-U009. Explicit target/part arguments win.
selection=(--part dn110_u009)
for option in "$@"; do
    case "$option" in
        --part|--part=*|--target|--target=*) selection=(); break ;;
    esac
done
exec bash "$root/vision/foundationpose/scripts/run_spark_yolo11m_convnext_foundationpose.sh" "${selection[@]}" "$@"
