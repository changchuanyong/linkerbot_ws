#!/usr/bin/env python3
"""把 A7 臂（默认右臂）开到一个 6D TCP 位姿，并报告到位误差。

约定
----
* 位姿：``x, y, z`` 单位米；``rx, ry, rz`` 单位弧度，外旋 ZYX
  （先绕 Z 轴转 rz，再绕 Y 轴转 ry，最后绕 X 轴转 rx）。
* 坐标系：SDK 的 ``world_frame="urdf"``，原点在机械臂基座中心。
* 装了工具/灵巧手时用 ``--tcp`` 给出末端到实际 TCP 的偏移（米），
  否则到位的是腕部末端而不是工具点。

用法
----
    # 只读当前 TCP / 关节，不动臂
    python tools/goto_pose.py --current

    # 只读现状 + 试解 IK，不动臂
    python tools/goto_pose.py --pose 0.30 -0.20 0.20 3.14 0 1.57 --check-only

    # 真正运动
    python tools/goto_pose.py --pose 0.30 -0.20 0.20 3.14 0 1.57

    # 左臂（can1）
    python tools/goto_pose.py --can can1 --side left --pose 0.0425 0.171 -0.504 0 0 0

    # 固定 IK 初值，避免 7 轴冗余导致每次构型不同
    python tools/goto_pose.py --pose 0.30 -0.20 0.20 3.14 0 1.57 --seed 0 0.3 0 1.2 0 0.6 0

前置
----
* CAN 已配置（默认 ``can0``，1 Mbit/s）。
* 同一接口没有其他控制进程在跑：不要同时运行 ``ros2 launch linker_arm_ros2``。
* 目标位姿已经在 URDF 基座坐标系下，SDK 不做坐标变换。

限制
----
* A7 只有 PP 点位控制，``move_p`` 的末端路径不保证直线；直线下探请改用 ``move_l``。
* ``move_p`` 返回表示估算时长结束，不是电机到位确认；本脚本用反馈速度判定静止。
* IK 用多组初值重试（主初值、零位、中位、固定随机序列），取关节位移最小且
  正运动学校验通过的解，避免局部收敛导致误报不可达。
* 单点单次执行，没有队列、重试和避障。
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time

NUM_JOINTS = 7

EXIT_OK = 0
EXIT_BAD_ARG = 2
EXIT_MOTION = 3
EXIT_NOT_SETTLED = 4
EXIT_CONNECT = 5
EXIT_INTERRUPTED = 130

DEFAULT_CAN = "can0"
DEFAULT_VELOCITY = 0.5  # rad/s，SDK 默认 0.5
DEFAULT_ACCELERATION = 5.0  # rad/s²，SDK 默认 10.0，先求稳
DEFAULT_TOL = 0.002  # m
DEFAULT_ROT_TOL = 0.02  # rad
DEFAULT_SETTLE_TIMEOUT = 2.0  # s

SETTLE_SPEED = 0.1  # rad/s；失能/保持时的速度噪声约 0.07，阈值不能设太小
SETTLE_SAMPLES = 3  # 连续满足多少次才算静止
FEEDBACK_MAX_AGE = 0.2  # s；力矩轮询周期 50 ms，50 ms 阈值会随机失败
SAMPLE_INTERVAL = 0.01  # s
IK_JUMP_TOL = 0.3  # rad
IK_SEED_ATTEMPTS = 8  # 多初值重试次数
IK_ACCEPT_POS = 1e-3  # m，IK 解的正运动学校验
IK_ACCEPT_ROT = 0.01  # rad


def _zyx_matrix(rx: float, ry: float, rz: float):
    """外旋 ZYX 欧拉角转旋转矩阵：R = Rz(rz) @ Ry(ry) @ Rx(rx)。"""
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return (
        (cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx),
        (sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx),
        (-sy, cy * sx, cy * cx),
    )


def _rotation_angle(a, b) -> float:
    """两个旋转矩阵之间的夹角，避免直接相减欧拉角。"""
    trace = sum(a[i][j] * b[i][j] for i in range(3) for j in range(3))
    cosine = max(-1.0, min(1.0, (trace - 1.0) / 2.0))
    return math.acos(cosine)


def _pose_errors(target, actual) -> tuple[float, float]:
    position = math.dist(
        (target.x, target.y, target.z), (actual.x, actual.y, actual.z)
    )
    target_rot = _zyx_matrix(target.rx, target.ry, target.rz)
    actual_rot = _zyx_matrix(actual.rx, actual.ry, actual.rz)
    return position, _rotation_angle(target_rot, actual_rot)


def _settle(arm, timeout: float) -> bool:
    """连续多次满足「反馈新鲜 + 关节速度低」才算静止。

    只判断「停没停」，精度由随后的位姿误差判断；速度噪声在失能状态可达
    0.07 rad/s，所以阈值取 0.1 而不是接近 0。
    """
    deadline = time.monotonic() + timeout
    stable = 0
    while time.monotonic() < deadline:
        feedback = arm.get_feedback()
        if feedback.is_fresh(FEEDBACK_MAX_AGE) and (
            max(abs(joint.velocity) for joint in feedback.joints) < SETTLE_SPEED
        ):
            stable += 1
            if stable >= SETTLE_SAMPLES:
                return True
        else:
            stable = 0
        time.sleep(SAMPLE_INTERVAL)
    return False


def _candidate_seeds(primary, limits):
    """主初值 + 零位 + 中位 + 固定随机序列，最多 IK_SEED_ATTEMPTS 组。"""
    seeds = [
        list(primary),
        [0.0] * NUM_JOINTS,
        [(low + high) / 2.0 for low, high in limits],
    ]
    rng = random.Random(0)
    while len(seeds) < IK_SEED_ATTEMPTS:
        seeds.append([rng.uniform(low, high) for low, high in limits])
    return seeds[:IK_SEED_ATTEMPTS]


def _solve_ik(arm, target, primary, current_angles, limits):
    """多初值求解，返回关节位移最小且正运动学校验通过的解。"""
    best = None
    for index, seed in enumerate(_candidate_seeds(primary, limits)):
        try:
            joints = arm.inverse_kinematics(target, current_angles=seed)
        except Exception:  # noqa: BLE001 - 换初值继续
            continue
        pose = arm.forward_kinematics(joints)
        position_error, rotation_error = _pose_errors(target, pose)
        if position_error > IK_ACCEPT_POS or rotation_error > IK_ACCEPT_ROT:
            continue
        movement = max(abs(a - b) for a, b in zip(joints, current_angles))
        if best is None or movement < best[0]:
            best = (movement, joints, position_error, rotation_error, index)
    return best


def _format_joints(angles) -> str:
    return "[" + ", ".join(f"{angle:+.3f}" for angle in angles) + "]"


def _parse_args(argv):
    parser = argparse.ArgumentParser(
        description="A7 臂：走到指定 6D TCP 位姿并报告到位误差",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--pose",
        nargs=6,
        type=float,
        required=False,
        default=None,
        metavar=("X", "Y", "Z", "RX", "RY", "RZ"),
        help="目标位姿：米 / 弧度，外旋 ZYX，URDF 基座坐标系；--current 时可省略",
    )
    parser.add_argument(
        "--current", action="store_true", help="只读打印当前 TCP / 关节，不运动"
    )
    parser.add_argument("--can", default=DEFAULT_CAN, help=f"CAN 接口，默认 {DEFAULT_CAN}")
    parser.add_argument(
        "--side",
        default="right",
        choices=("left", "right"),
        help="left 臂 61-67 / right 臂 51-57，默认 right",
    )
    parser.add_argument(
        "--tcp",
        nargs=3,
        type=float,
        default=[0.0, 0.0, 0.0],
        metavar=("DX", "DY", "DZ"),
        help="末端到实际 TCP 的偏移，米",
    )
    parser.add_argument(
        "--seed",
        nargs=NUM_JOINTS,
        type=float,
        default=None,
        metavar="Q",
        help="固定 IK 初值（7 个关节角），不给则用当前关节角",
    )
    parser.add_argument(
        "--velocity",
        type=float,
        default=DEFAULT_VELOCITY,
        help=f"速度上限 rad/s，默认 {DEFAULT_VELOCITY}",
    )
    parser.add_argument(
        "--acceleration",
        type=float,
        default=DEFAULT_ACCELERATION,
        help=f"加速度上限 rad/s²，默认 {DEFAULT_ACCELERATION}",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=DEFAULT_TOL,
        help=f"位置误差阈值 m，默认 {DEFAULT_TOL}",
    )
    parser.add_argument(
        "--rot-tol",
        type=float,
        default=DEFAULT_ROT_TOL,
        help=f"姿态误差阈值 rad，默认 {DEFAULT_ROT_TOL}",
    )
    parser.add_argument(
        "--settle-timeout",
        type=float,
        default=DEFAULT_SETTLE_TIMEOUT,
        help=f"静止判定超时 s，默认 {DEFAULT_SETTLE_TIMEOUT}",
    )
    parser.add_argument(
        "--max-joint-delta",
        type=float,
        default=0.3,
        help="允许的最大单关节位移 rad（超过则拒绝运动），默认 0.3",
    )
    parser.add_argument(
        "--check-only", action="store_true", help="只读现状并试解 IK，不动臂"
    )
    parser.add_argument(
        "--home", action="store_true", help="使能后先回零，再到目标点"
    )
    args = parser.parse_args(argv)

    if args.current:
        if args.pose is not None:
            parser.error("--current 与 --pose 只能二选一")
        if args.home:
            parser.error("--current 与 --home 不能同时使用")
        if args.check_only:
            parser.error("--current 与 --check-only 不能同时使用")
    elif args.pose is None:
        parser.error("需要 --pose X Y Z RX RY RZ，或用 --current 只读")

    if args.pose is not None and not all(math.isfinite(value) for value in args.pose):
        parser.error("--pose 的 6 个值必须是有限数")
    if not all(math.isfinite(value) for value in args.tcp):
        parser.error("--tcp 的 3 个值必须是有限数")
    if args.seed is not None and not all(math.isfinite(value) for value in args.seed):
        parser.error("--seed 的 7 个值必须是有限数")
    if not 0.0 < args.velocity <= 50.0:
        parser.error("--velocity 必须在 (0, 50] rad/s")
    if not 1.0 <= args.acceleration <= 50.0:
        parser.error("--acceleration 必须在 [1, 50] rad/s²")
    if not 0.0 < args.tol:
        parser.error("--tol 必须为正数")
    if not 0.0 < args.rot_tol:
        parser.error("--rot-tol 必须为正数")
    if not 0.0 < args.settle_timeout:
        parser.error("--settle-timeout 必须为正数")
    if not 0.0 < args.max_joint_delta <= math.pi:
        parser.error("--max-joint-delta 必须在 (0, π] rad")
    if args.pose is not None and abs(args.pose[4]) > math.pi / 2:
        print(
            f"警告：ry={args.pose[4]:.3f} 超出 [-π/2, π/2]，确认姿态定义是否一致",
            file=sys.stderr,
        )
    return args


def _run(args, A7, Pose) -> int:
    try:
        arm = A7(
            side=args.side,
            interface_name=args.can,
            tcp_offset=list(args.tcp),
            world_frame="urdf",
        )
    except Exception as error:  # noqa: BLE001 - 连接失败需要原始原因
        print(f"连接失败（CAN {args.can} / side={args.side}）：{error}", file=sys.stderr)
        print("检查：接口名、1 Mbit/s 配置、电机供电、是否已有其他进程占用", file=sys.stderr)
        return EXIT_CONNECT

    enabled = False
    try:
        current_pose = arm.get_pose()
        current_angles = arm.get_angles()
        print(f"当前 TCP: ({current_pose.x:.4f}, {current_pose.y:.4f}, {current_pose.z:.4f}, "
              f"{current_pose.rx:.4f}, {current_pose.ry:.4f}, {current_pose.rz:.4f})")
        print(f"当前关节: {_format_joints(current_angles)}")

        if args.current:
            print("--current：只读，未使能、未运动")
            return EXIT_OK

        target = Pose.from_list(list(args.pose))
        limits = arm.get_joint_limits()
        primary = list(args.seed) if args.seed is not None else list(current_angles)

        best = _solve_ik(arm, target, primary, current_angles, limits)
        if best is None:
            print("IK 失败：多组初值都未收敛，目标可能不可达", file=sys.stderr)
            return EXIT_BAD_ARG
        movement, solution, ik_position_error, ik_rotation_error, seed_index = best
        print(f"IK 解（初值 #{seed_index}）: {_format_joints(solution)}")
        print(
            f"IK 校验: 位置 {ik_position_error * 1000:.3f} mm，"
            f"姿态 {ik_rotation_error:.4f} rad，关节最大位移 {movement:.3f} rad"
        )
        if movement > IK_JUMP_TOL:
            print(
                f"警告：相对当前构型位移 {movement:.3f} rad，可能跨构型",
                file=sys.stderr,
            )
        if movement > args.max_joint_delta:
            print(
                f"拒绝运动：关节最大位移 {movement:.3f} rad 超过上限 "
                f"{args.max_joint_delta:.3f} rad；换更近的目标或分段接近",
                file=sys.stderr,
            )
            return EXIT_BAD_ARG

        if args.check_only:
            print("--check-only：未使能、未运动")
            return EXIT_OK

        arm.enable()
        enabled = True
        arm.set_velocities([args.velocity] * NUM_JOINTS)
        arm.set_accelerations([args.acceleration] * NUM_JOINTS)
        if args.home:
            print("回零中...")
            arm.home(blocking=True)

        try:
            arm.move_p(target, current_angles=solution)
        except Exception as error:  # noqa: BLE001 - 运动失败需要急停
            print(f"运动失败：{error}", file=sys.stderr)
            try:
                arm.emergency_stop()
                print("已尝试软件急停", file=sys.stderr)
            except Exception as stop_error:  # noqa: BLE001
                print(f"急停失败：{stop_error}", file=sys.stderr)
            return EXIT_MOTION

        if not _settle(arm, args.settle_timeout):
            print(
                f"未在 {args.settle_timeout:.1f}s 内静止，检查负载、加速度或是否卡住",
                file=sys.stderr,
            )
            return EXIT_NOT_SETTLED

        actual = arm.get_pose()
        position_error, rotation_error = _pose_errors(target, actual)
        print(f"目标 TCP: ({target.x:.4f}, {target.y:.4f}, {target.z:.4f}, "
              f"{target.rx:.4f}, {target.ry:.4f}, {target.rz:.4f})")
        print(f"实测 TCP: ({actual.x:.4f}, {actual.y:.4f}, {actual.z:.4f}, "
              f"{actual.rx:.4f}, {actual.ry:.4f}, {actual.rz:.4f})")
        print(f"误差: 位置 {position_error * 1000:.3f} mm，姿态 {rotation_error:.4f} rad")

        if position_error > args.tol or rotation_error > args.rot_tol:
            print("超出阈值", file=sys.stderr)
            return EXIT_NOT_SETTLED
        return EXIT_OK
    finally:
        if enabled:
            try:
                arm.disable()
            except Exception as error:  # noqa: BLE001 - 清理失败只报告
                print(f"disable 失败：{error}", file=sys.stderr)
        try:
            arm.close()
        except Exception as error:  # noqa: BLE001 - 清理失败只报告
            print(f"close 失败：{error}", file=sys.stderr)


def main(argv=None) -> int:
    args = _parse_args(argv)

    try:
        from linkerbot_arm import A7, Pose
    except ImportError as error:
        print(f"无法导入 linkerbot_arm：{error}", file=sys.stderr)
        print("先激活装好 SDK 的 venv，例如 source ~/.venvs/linkerbot-arm-jazzy/bin/activate",
              file=sys.stderr)
        return EXIT_CONNECT

    try:
        return _run(args, A7, Pose)
    except KeyboardInterrupt:
        print("\n已中断，臂已尝试失能", file=sys.stderr)
        return EXIT_INTERRUPTED


if __name__ == "__main__":
    sys.exit(main())
