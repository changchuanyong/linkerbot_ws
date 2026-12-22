#!/usr/bin/env python3
"""阶段 4：同一 TCP 目标重复 20 次，统计 max / RMS 重复性。

做法
----
  1. 记录当前位姿作为「离开点」（也可用 --away 指定）；
  2. 使能一次，整个测试保持使能；
  3. 每轮：离开点 → 目标点，静止后读 get_pose()；
  4. 统计相对目标、相对均值的 max / RMS，以及各轴 σ。

不会在测试中途失能，结束时统一失能；中途异常会尝试软件急停。

用法
----
    # 只读：只解 IK 预检，不动臂
    $PY tools/repeat_pose.py --pose 0.0042 -0.1917 0.7134 0.3778 -0.0612 3.0744 --check-only

    # 真正跑 20 次（离开点默认用当前位姿）
    $PY tools/repeat_pose.py --pose 0.0042 -0.1917 0.7134 0.3778 -0.0612 3.0744

    # 显式指定离开点，并记录 CSV
    $PY tools/repeat_pose.py --pose ... --away ... --csv tools/repeat.csv

退出码：0 通过 / 2 参数或 IK / 3 运动异常 / 4 未静止或超差 / 5 连接失败 / 130 中断。

安全
----
无碰撞检测；离开点与目标之间会来回运动 2*N 次，运行前确认工作空间无人、无遮挡。
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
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
DEFAULT_VELOCITY = 0.2  # rad/s，比 SDK 默认 0.5 慢，先求稳
DEFAULT_ACCELERATION = 2.0  # rad/s²
DEFAULT_TOL = 0.002  # m
DEFAULT_ROT_TOL = 0.02  # rad
DEFAULT_REPEAT = 20
DEFAULT_SETTLE_TIMEOUT = 2.0  # s

SETTLE_SPEED = 0.1  # rad/s；失能保持时速度噪声约 0.07
SETTLE_SAMPLES = 3
FEEDBACK_MAX_AGE = 0.2  # s；力矩轮询周期 50 ms
SAMPLE_INTERVAL = 0.01  # s
IK_JUMP_TOL = 0.3  # rad，超过则警告跨构型
IK_SEED_ATTEMPTS = 8
IK_ACCEPT_POS = 1e-3  # m
IK_ACCEPT_ROT = 0.01  # rad


def _parse_args(argv):
    parser = argparse.ArgumentParser(
        description="A7 右臂：同一 TCP 目标重复多次，统计重复性",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--pose",
        nargs=6,
        type=float,
        required=True,
        metavar=("X", "Y", "Z", "RX", "RY", "RZ"),
        help="目标位姿：米 / 弧度，外旋 ZYX，URDF 基座坐标系",
    )
    parser.add_argument("--can", default=DEFAULT_CAN, help=f"CAN 接口，默认 {DEFAULT_CAN}")
    parser.add_argument(
        "--tcp",
        nargs=3,
        type=float,
        default=[0.0, 0.0, 0.0],
        metavar=("DX", "DY", "DZ"),
        help="末端到实际 TCP 的偏移，米",
    )
    parser.add_argument(
        "--away",
        nargs=6,
        type=float,
        default=None,
        metavar=("X", "Y", "Z", "RX", "RY", "RZ"),
        help="每轮先去的「离开点」，默认用启动时当前位姿",
    )
    parser.add_argument(
        "--repeat", type=int, default=DEFAULT_REPEAT, help=f"重复次数，默认 {DEFAULT_REPEAT}"
    )
    parser.add_argument(
        "--seed",
        nargs=NUM_JOINTS,
        type=float,
        default=None,
        metavar="Q",
        help="固定 IK 初值（7 个关节角），不给则用当前关节角",
    )
    parser.add_argument("--velocity", type=float, default=DEFAULT_VELOCITY, help="rad/s")
    parser.add_argument("--acceleration", type=float, default=DEFAULT_ACCELERATION, help="rad/s²")
    parser.add_argument("--tol", type=float, default=DEFAULT_TOL, help="位置误差阈值 m")
    parser.add_argument("--rot-tol", type=float, default=DEFAULT_ROT_TOL, help="姿态误差阈值 rad")
    parser.add_argument(
        "--settle-timeout", type=float, default=DEFAULT_SETTLE_TIMEOUT, help="静止判定超时 s"
    )
    parser.add_argument(
        "--max-joint-delta",
        type=float,
        default=0.3,
        help="允许的最大单关节位移 rad（超过则拒绝运动）",
    )
    parser.add_argument(
        "--pause", type=float, default=0.0, help="每轮之间额外停顿 s，默认 0"
    )
    parser.add_argument("--csv", default=None, help="把每次结果写到 CSV")
    parser.add_argument("--check-only", action="store_true", help="只解 IK 预检，不动臂")
    args = parser.parse_args(argv)

    if not all(math.isfinite(value) for value in args.pose):
        parser.error("--pose 的 6 个值必须是有限数")
    if args.away is not None and not all(math.isfinite(value) for value in args.away):
        parser.error("--away 的 6 个值必须是有限数")
    if not all(math.isfinite(value) for value in args.tcp):
        parser.error("--tcp 的 3 个值必须是有限数")
    if args.seed is not None and not all(math.isfinite(value) for value in args.seed):
        parser.error("--seed 的 7 个值必须是有限数")
    if not 1 <= args.repeat <= 100:
        parser.error("--repeat 必须在 1-100")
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
    if args.pause < 0.0:
        parser.error("--pause 不能为负")
    if abs(args.pose[4]) > math.pi / 2:
        print(
            f"警告：ry={args.pose[4]:.3f} 超出 [-π/2, π/2]，确认姿态定义是否一致",
            file=sys.stderr,
        )
    return args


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


def _pose_line(pose) -> str:
    return (
        f"({pose.x:+.4f}, {pose.y:+.4f}, {pose.z:+.4f}, "
        f"{pose.rx:+.4f}, {pose.ry:+.4f}, {pose.rz:+.4f})"
    )


def _format_joints(angles) -> str:
    return "[" + ", ".join(f"{angle:+.3f}" for angle in angles) + "]"


def _settle(arm, timeout: float) -> bool:
    """连续多次满足「反馈新鲜 + 关节速度低」才算静止。"""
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
    """多初值求解，取关节位移最小且正运动学校验通过的解。"""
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


def _plan(arm, label: str, target, primary, current_angles, limits, max_delta):
    """解 IK 并校验，返回 (joints, movement)。不可行时返回 None。"""
    best = _solve_ik(arm, target, primary, current_angles, limits)
    if best is None:
        print(f"{label} IK 失败：多组初值都未收敛，目标可能不可达", file=sys.stderr)
        return None
    movement, solution, ik_pos, ik_rot, seed_index = best
    print(
        f"{label} 解（初值 #{seed_index}）: {_format_joints(solution)}  "
        f"IK 校验 位置 {ik_pos * 1000:.3f} mm，姿态 {ik_rot:.4f} rad，"
        f"关节最大位移 {movement:.3f} rad"
    )
    if movement > IK_JUMP_TOL:
        print(f"警告：{label} 相对当前构型位移 {movement:.3f} rad，可能跨构型", file=sys.stderr)
    if movement > max_delta:
        print(
            f"拒绝运动：{label} 关节最大位移 {movement:.3f} rad 超过上限 {max_delta:.3f} rad",
            file=sys.stderr,
        )
        return None
    return solution, movement


def _stats(values):
    """返回 (min, max, rms, mean, pstdev)，空列表返回 None。"""
    if not values:
        return None
    mean = statistics.fmean(values)
    rms = math.sqrt(statistics.fmean([value * value for value in values]))
    return min(values), max(values), rms, mean, statistics.pstdev(values)


def _print_summary(rows, target, args) -> None:
    count = len(rows)
    position_errors = [row["pos_err_mm"] for row in rows]
    rotation_errors = [row["rot_err_rad"] for row in rows]
    xs = [row["x"] for row in rows]
    ys = [row["y"] for row in rows]
    zs = [row["z"] for row in rows]

    mean_pose = (statistics.fmean(xs), statistics.fmean(ys), statistics.fmean(zs))
    deviations = [
        math.dist((row["x"], row["y"], row["z"]), mean_pose) * 1000.0 for row in rows
    ]
    spread = 0.0
    for i in range(count):
        for j in range(i + 1, count):
            spread = max(
                spread,
                math.dist(
                    (rows[i]["x"], rows[i]["y"], rows[i]["z"]),
                    (rows[j]["x"], rows[j]["y"], rows[j]["z"]),
                )
                * 1000.0,
            )

    joint_angles = [row["angles"] for row in rows]
    joint_sigma = [
        statistics.pstdev([angles[index] for angles in joint_angles])
        for index in range(NUM_JOINTS)
    ]

    print(f"\n=== 重复性 n={count}（同一目标）===")
    stats = _stats(position_errors)
    print(
        f"到位误差 位置: max {stats[1]:.3f} mm, RMS {stats[2]:.3f} mm  "
        f"姿态: max {_stats(rotation_errors)[1]:.4f} rad, "
        f"RMS {_stats(rotation_errors)[2]:.4f} rad"
    )
    print(
        f"相对均值 位置: max {max(deviations):.3f} mm, "
        f"RMS {math.sqrt(statistics.fmean([d * d for d in deviations])):.3f} mm, "
        f"最大两点间距 {spread:.3f} mm"
    )
    print(
        "各轴 1σ: "
        + ", ".join(
            f"{axis} {value * 1000:.3f} mm"
            for axis, value in zip(("X", "Y", "Z"), (statistics.pstdev(xs),
                                                    statistics.pstdev(ys),
                                                    statistics.pstdev(zs)))
        )
    )
    print(
        "关节 1σ: "
        + " ".join(f"J{index + 1} {value:.4f}" for index, value in enumerate(joint_sigma))
    )
    print(f"均值 TCP: ({mean_pose[0]:+.4f}, {mean_pose[1]:+.4f}, {mean_pose[2]:+.4f})")

    position_ok = max(position_errors) <= args.tol
    rotation_ok = max(rotation_errors) <= args.rot_tol
    print(
        f"判据：位置 max {max(position_errors):.3f} mm "
        f"{'<=' if position_ok else '>'} {args.tol * 1000:.1f} mm，"
        f"姿态 max {max(rotation_errors):.4f} rad "
        f"{'<=' if rotation_ok else '>'} {args.rot_tol:.4f} rad"
    )
    print(f"结论：{'通过' if position_ok and rotation_ok else '不通过'}")
    return position_ok and rotation_ok


def _write_csv(path: str, rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["iter", "x", "y", "z", "rx", "ry", "rz", "pos_err_mm", "rot_err_rad", "settled"]
        )
        for row in rows:
            writer.writerow(
                [
                    row["iter"],
                    f"{row['x']:.6f}",
                    f"{row['y']:.6f}",
                    f"{row['z']:.6f}",
                    f"{row['rx']:.6f}",
                    f"{row['ry']:.6f}",
                    f"{row['rz']:.6f}",
                    f"{row['pos_err_mm']:.4f}",
                    f"{row['rot_err_rad']:.6f}",
                    row["settled"],
                ]
            )
    print(f"CSV 已写入 {path}")


def _run(args, A7, Pose) -> int:
    from can_identity import resolve_arm

    try:
        arm = A7(
            side="right",
            interface_name=resolve_arm(args.can, "right"),
            tcp_offset=list(args.tcp),
            world_frame="urdf",
        )
    except Exception as error:  # noqa: BLE001 - 连接失败需要原始原因
        print(f"连接失败（CAN {args.can}）：{error}", file=sys.stderr)
        print("检查：接口名、1 Mbit/s 配置、电机供电、是否已有其他进程占用", file=sys.stderr)
        return EXIT_CONNECT

    enabled = False
    try:
        current_pose = arm.get_pose()
        current_angles = arm.get_angles()
        limits = arm.get_joint_limits()
        target = Pose.from_list(list(args.pose))
        away = (
            Pose.from_list(list(args.away)) if args.away is not None else current_pose
        )
        primary = list(args.seed) if args.seed is not None else list(current_angles)

        print(f"CAN {args.can} / 目标: {_pose_line(target)}")
        print(f"当前 TCP: {_pose_line(current_pose)}")
        print(f"当前关节: {_format_joints(current_angles)}")
        print(f"离开点: {_pose_line(away)}")

        plan_target = _plan(
            arm, "目标", target, primary, current_angles, limits, args.max_joint_delta
        )
        if plan_target is None:
            return EXIT_BAD_ARG
        plan_away = _plan(
            arm, "离开点", away, current_angles, current_angles, limits, args.max_joint_delta
        )
        if plan_away is None:
            return EXIT_BAD_ARG

        if args.check_only:
            print("--check-only：未使能、未运动")
            return EXIT_OK

        rows = []
        arm.enable()
        enabled = True
        arm.set_velocities([args.velocity] * NUM_JOINTS)
        arm.set_accelerations([args.acceleration] * NUM_JOINTS)
        print(f"\n已使能，开始 {args.repeat} 轮（每轮 离开点 → 目标）...")

        started = time.monotonic()
        for iteration in range(1, args.repeat + 1):
            # 先回离开点，再回目标点；每次都用当前角度重新解 IK
            for label, pose in (("离开点", away), ("目标", target)):
                current_angles = arm.get_angles()
                plan = _plan(
                    arm,
                    f"第 {iteration} 轮 {label}",
                    pose,
                    current_angles,
                    current_angles,
                    limits,
                    args.max_joint_delta,
                )
                if plan is None:
                    print("预检未通过，停止测试", file=sys.stderr)
                    return EXIT_BAD_ARG
                solution, _ = plan
                try:
                    arm.move_p(pose, current_angles=solution)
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
                        f"第 {iteration} 轮 {label} 未在 {args.settle_timeout:.1f}s 内静止，"
                        f"检查负载、加速度或是否卡住",
                        file=sys.stderr,
                    )
                    return EXIT_NOT_SETTLED

            actual = arm.get_pose()
            angles = arm.get_angles()
            position_error, rotation_error = _pose_errors(target, actual)
            row = {
                "iter": iteration,
                "x": actual.x,
                "y": actual.y,
                "z": actual.z,
                "rx": actual.rx,
                "ry": actual.ry,
                "rz": actual.rz,
                "pos_err_mm": position_error * 1000.0,
                "rot_err_rad": rotation_error,
                "settled": 1,
                "angles": angles,
            }
            rows.append(row)
            print(
                f"[{iteration:>2}/{args.repeat}] 到位 {position_error * 1000:6.3f} mm / "
                f"{rotation_error:.4f} rad  TCP ({actual.x:+.4f}, {actual.y:+.4f}, "
                f"{actual.z:+.4f}, {actual.rx:+.4f}, {actual.ry:+.4f}, {actual.rz:+.4f})"
            )
            if args.pause:
                time.sleep(args.pause)

        elapsed = time.monotonic() - started
        passed = _print_summary(rows, target, args)
        print(f"总耗时 {elapsed:.1f}s（{elapsed / max(len(rows), 1):.1f}s/轮）")
        if args.csv:
            try:
                _write_csv(args.csv, rows)
            except OSError as error:
                print(f"写 CSV 失败：{error}", file=sys.stderr)
        return EXIT_OK if passed else EXIT_NOT_SETTLED
    except KeyboardInterrupt:
        print("\n已中断，臂将失能", file=sys.stderr)
        return EXIT_INTERRUPTED
    finally:
        if enabled:
            try:
                arm.disable()
                print("已失能")
            except Exception as error:  # noqa: BLE001
                print(f"disable 失败：{error}", file=sys.stderr)
        try:
            arm.close()
        except Exception as error:  # noqa: BLE001
            print(f"close 失败：{error}", file=sys.stderr)


def main(argv=None) -> int:
    args = _parse_args(argv)

    try:
        from workspace_sdk import use_sdk
        use_sdk("arm")
        from linkerbot_arm import A7, Pose
    except ImportError as error:
        print(f"无法导入 linkerbot_arm：{error}", file=sys.stderr)
        print(
            "直接跑系统 python 会失败，用 venv："
            "$PWD/.venvs/linkerbot-arm-jazzy/bin/python tools/repeat_pose.py ...",
            file=sys.stderr,
        )
        return EXIT_CONNECT

    try:
        return _run(args, A7, Pose)
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        return EXIT_INTERRUPTED


if __name__ == "__main__":
    sys.exit(main())
