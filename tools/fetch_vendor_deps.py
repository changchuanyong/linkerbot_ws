#!/usr/bin/env python3
"""Check out the third-party dependencies pinned by this workspace."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


WORKSPACE = Path(__file__).resolve().parents[1]
CONVEYOR_DEPENDENCY = (
    "linker-sim-mujoco",
    "https://github.com/linker-bot/linker-sim-mujoco.git",
    "32139eb5571105cb046711d03faf7fe3e5da96ab",
)
ASSET_REVISION = "e9ecaf31fdbfe80c95debe56764a54f87a78e713"
SDK_DEPENDENCIES = (
    (
        "linkerbot-transport",
        "https://github.com/linker-bot/linkerbot-transport.git",
        "31115964596017a259be39b8799b3609ae9512da",
    ),
    (
        "linkerbot-arm-python",
        "https://github.com/linker-bot/linkerbot-arm-python-sdk.git",
        "a90d29fc9bfddf4fba6319d946b189b0f11e2a22",
    ),
)
HAND_DEPENDENCY = (
    "linkerbot-hand-python",
    "https://github.com/linker-bot/linkerbot-hand-python-sdk.git",
    "e5c036076463e5094d9868babc5b7dbb497391e2",
)
SIM_REFERENCE_DEPENDENCY = (
    "xiaobing_code",
    "https://github.com/DianJingLab/xiaobing_code.git",
    "ea57a124dcf69206755c8a0ffc88b1ecfb2508b0",
)
ROS2_DEPENDENCY = (
    "linkerbot-arm-ros2",
    "https://github.com/linker-bot/linkerbot-arm-ros2-sdk.git",
    "9188144b6830dcbbedca6e4f3d191f381cf5bf9a",
)
ORBBEC_DEPENDENCY = (
    "OrbbecSDK_ROS2",
    "https://github.com/orbbec/OrbbecSDK_ROS2.git",
    "3812e0f5adbb5a3796242bdff0ef90d173f7ca2f",
)
# Keep in sync with fastrua/upstream.json (tools/deploy_fastrua.py verifies the pin).
FASTRUA_DEPENDENCY = (
    "Fast-RUA",
    "https://github.com/roboterax/Fast-RUA.git",
    "5c2f02c3d39a2fb89b7c31e9df61e7ded58ababc",
)


def fetch(vendor_dir: Path, name: str, url: str, revision: str) -> None:
    target = vendor_dir / name
    if target.exists() or target.is_symlink():
        if not (target / ".git").exists():
            raise ValueError(f"{target} exists without a Git checkout")
        actual = subprocess.check_output(
            ["git", "-C", str(target), "rev-parse", "--verify", "HEAD"], text=True
        ).strip()
        if actual != revision:
            raise ValueError(f"{target} is at {actual}, expected {revision}. Existing checkout preserved.")
        print(f"{name}: {revision} (existing checkout)", flush=True)
        return

    with TemporaryDirectory(prefix=f".{name}-", dir=vendor_dir) as staging:
        checkout = Path(staging) / name
        subprocess.run(["git", "clone", "--no-checkout", "--", url, str(checkout)], check=True)
        subprocess.run(["git", "-C", str(checkout), "checkout", "--detach", revision], check=True)
        checkout.rename(target)
    print(f"{name}: {revision}", flush=True)


def prepare_conveyor(repo: Path) -> None:
    assets = repo / "packages/linker-robot-assets"
    if not (assets / ".git").exists():
        subprocess.run(
            ["git", "submodule", "update", "--init", "--depth=1", "--", "packages/linker-robot-assets"],
            cwd=repo, check=True, env=dict(os.environ, GIT_LFS_SKIP_SMUDGE="1"),
        )
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=assets, text=True).strip()
    if revision != ASSET_REVISION:
        raise ValueError(f"Unexpected robot assets revision {revision}, expected {ASSET_REVISION}")
    includes = ",".join(
        f"src/linker_robot_assets/assets/components/{component}/**"
        for component in ("arms/a7_lite", "bases/a7_lite_torso", "hands/linkerhand_o6")
    )
    subprocess.run(["git", "lfs", "pull", f"--include={includes}"], cwd=assets, check=True)
    patch = str(WORKSPACE / "tools/linker-sim-conveyor.patch")
    applied = subprocess.run(
        ["git", "apply", "--reverse", "--check", patch], cwd=repo, stderr=subprocess.DEVNULL
    )
    if applied.returncode:
        subprocess.run(["git", "apply", "--check", patch], cwd=repo, check=True)
        subprocess.run(["git", "apply", patch], cwd=repo, check=True)
    print(f"Conveyor patch ready, A7/O6 assets at {revision}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-ros2", action="store_true", help="also fetch the optional ROS 2 driver")
    parser.add_argument(
        "--with-orbbec",
        action="store_true",
        help="also fetch the pinned Orbbec ROS 2 camera driver",
    )
    parser.add_argument(
        "--sim-only",
        action="store_true",
        help="fetch only optional simulation sources, not robot hardware SDKs",
    )
    parser.add_argument(
        "--with-sim-reference",
        action="store_true",
        help="also fetch the pinned A7/O6 MuJoCo model source and its bundled assets",
    )
    parser.add_argument(
        "--with-hand",
        action="store_true",
        help="also fetch the O6 hand SDK (not used by the arm tools)",
    )
    parser.add_argument("--with-conveyor", action="store_true", help="prepare A7 Lite/O6 simulator and LFS meshes")
    parser.add_argument(
        "--with-fastrua",
        action="store_true",
        help="also fetch the pinned Fast-RUA upstream (adapter injected by tools/deploy_fastrua.py)",
    )
    args = parser.parse_args()
    if args.sim_only and not (args.with_sim_reference or args.with_conveyor):
        parser.error("--sim-only requires --with-sim-reference or --with-conveyor")
    if args.sim_only and (args.with_hand or args.with_ros2 or args.with_orbbec):
        parser.error("--sim-only cannot be combined with --with-hand, --with-ros2 or --with-orbbec")
    dependencies = () if args.sim_only else SDK_DEPENDENCIES
    if args.with_hand:
        dependencies += (HAND_DEPENDENCY,)
    if args.with_ros2:
        dependencies += (ROS2_DEPENDENCY,)
    if args.with_orbbec:
        dependencies += (ORBBEC_DEPENDENCY,)
    if args.with_sim_reference:
        dependencies += (SIM_REFERENCE_DEPENDENCY,)
    if args.with_fastrua:
        dependencies += (FASTRUA_DEPENDENCY,)
    vendor_dir = WORKSPACE / "third_party"
    try:
        if vendor_dir.resolve() != vendor_dir:
            raise ValueError(f"Expected a local directory for {vendor_dir}")
        vendor_dir.mkdir(exist_ok=True)
        for name, url, revision in dependencies:
            fetch(vendor_dir, name, url, revision)
        if args.with_conveyor:
            fetch(vendor_dir, *CONVEYOR_DEPENDENCY)
            prepare_conveyor(vendor_dir / CONVEYOR_DEPENDENCY[0])
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Vendor dependency setup failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
