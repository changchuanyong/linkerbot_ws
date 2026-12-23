#!/usr/bin/env python3
"""复位 → 到指定 TCP 位姿 → 保持使能（力矩保持）。

流程
----
  1. **复位**：关节回到全零（SDK ``home()``，关节空间插值）。零位 TCP 与
     当前 TCP 只差约 4 cm，但 J3/J5 会大角度自运动，脚本会先离线采样
     TCP 轨迹并给出最大关节位移 / TCP 扫掠，超过门槛直接拒绝。
  2. **到位**：从复位后构型解 IK，写死该解后 ``move_p`` 过去，静止后读误差。
  3. **保持**：不再失能，定时打印位置误差、漂移、速度、使能状态、温度；
     保持到 ``--hold-seconds`` 结束（默认 60 s），或 ``--hold-forever`` 一直
     保持到 Ctrl+C / SIGTERM / 停止文件出现；另有一个 ``--max-hold-seconds``
     硬上限（默认 3600 s），防止后台进程被杀时臂长期带电。
     保持期间始终使能，位置环顶住重力；A7 力矩反馈一直是 0，判据只能看
     位置漂移和使能位，不能看力矩数值。

用法
----
    # 只读预检：打印复位与到位的运动量，不动臂
    $PY tools/home_goto_hold.py --pose 0.0042 -0.1917 0.7134 0.3778 -0.0612 3.0744 --check-only

    # 复位 → 到位 → 保持 60 s
    $PY tools/home_goto_hold.py --pose 0.0042 -0.1917 0.7134 0.3778 -0.0612 3.0744

    # 只复位 + 保持当前姿态 30 s（不再到目标）
    $PY tools/home_goto_hold.py --no-goto --hold-seconds 30

退出码：0 成功 / 2 参数或 IK 或运动量超限 / 3 运动异常 / 4 未静止、超差或
保持失败 / 5 连接失败 / 130 中断。

安全
----
无碰撞检测；复位会让 J3/J5 大幅转动（TCP 基本不动）。运行前确认臂周清空、
人站急停旁。保持阶段不要无人。
"""

from __future__ import annotations

import runlog

import argparse
import math
import pathlib
import random
import signal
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
DEFAULT_VELOCITY = 0.2  # rad/s
DEFAULT_ACCELERATION = 2.0  # rad/s²
DEFAULT_TOL = 0.002  # m
DEFAULT_ROT_TOL = 0.02  # rad
DEFAULT_SETTLE_TIMEOUT = 3.0  # s
DEFAULT_HOLD_SECONDS = 60.0
DEFAULT_REPORT_INTERVAL = 1.0  # s
DEFAULT_MAX_HOLD_SECONDS = 3600.0  # s，--hold-forever 的硬上限
DEFAULT_HOLD_SETTLE_SECONDS = 3.0  # s，复位/到位后先稳定再计漂移
DEFAULT_MAX_HOME_DELTA = 2.5  # rad
DEFAULT_MAX_JOINT_DELTA = 2.0  # rad
DEFAULT_MAX_TCP_SWEEP = 0.15  # m
HOME_TOL = 0.01  # rad，复位后各关节离零的允许偏差

SETTLE_SPEED = 0.1  # rad/s
SETTLE_SAMPLES = 3
FEEDBACK_MAX_AGE = 0.2  # s
SAMPLE_INTERVAL = 0.01  # s
JOIN_EPS = 1e-4  # 到达判定；避免白等

IK_JUMP_TOL = 0.3  # rad，超过只警告
IK_SEED_ATTEMPTS = 10
IK_ACCEPT_POS = 1e-3  # m
IK_ACCEPT_ROT = 0.01  # rad


def _parse_args(argv):
    parser = argparse.ArgumentParser(
        description="A7 右臂：复位 → 到指定 TCP 位姿 → 保持使能",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--pose",
        nargs=6,
        type=float,
        default=None,
        metavar=("X", "Y", "Z", "RX", "RY", "RZ"),
        help="目标位姿：米 / 弧度，外旋 ZYX，URDF 基座坐标系；--no-goto 时可省略",
    )
    parser.add_argument("--can", default=DEFAULT_CAN, help=f"CAN 接口，默认 {DEFAULT_CAN}")
    parser.add_argument(
        "--side", default="right", choices=("left", "right"), help="right 臂 51-57 / left 臂 61-67，默认 right"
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
        help="固定 IK 初值（7 个关节角），不给则用复位后零位",
    )
    parser.add_argument("--velocity", type=float, default=DEFAULT_VELOCITY, help="rad/s")
    parser.add_argument("--acceleration", type=float, default=DEFAULT_ACCELERATION, help="rad/s²")
    parser.add_argument(
        "--no-home", action="store_true", help="跳过复位，直接从当前位置到目标"
    )
    parser.add_argument(
        "--no-goto", action="store_true", help="只复位 + 保持，不到目标位姿"
    )
    parser.add_argument(
        "--hold-seconds",
        type=float,
        default=DEFAULT_HOLD_SECONDS,
        help=f"到达后保持使能的秒数，默认 {DEFAULT_HOLD_SECONDS:.0f}；0=到位后立即失能",
    )
    parser.add_argument(
        "--hold-forever",
        action="store_true",
        help="一直保持，直到 Ctrl+C / SIGTERM / 停止文件出现；忽略 --hold-seconds",
    )
    parser.add_argument(
        "--max-hold-seconds",
        type=float,
        default=DEFAULT_MAX_HOLD_SECONDS,
        help=f"--hold-forever 的硬上限 s，默认 {DEFAULT_MAX_HOLD_SECONDS:.0f}",
    )
    parser.add_argument(
        "--stop-file",
        default=None,
        help="保持期间若该文件存在则优雅停止（适用于后台运行）",
    )
    parser.add_argument(
        "--report-interval", type=float, default=DEFAULT_REPORT_INTERVAL, help="保持阶段打印周期 s"
    )
    parser.add_argument(
        "--hold-settle-seconds",
        type=float,
        default=DEFAULT_HOLD_SETTLE_SECONDS,
        help=f"复位/到位后先稳定多久再开始计漂移，默认 {DEFAULT_HOLD_SETTLE_SECONDS:.0f}s",
    )
    parser.add_argument("--tol", type=float, default=DEFAULT_TOL, help="到位位置误差阈值 m")
    parser.add_argument("--rot-tol", type=float, default=DEFAULT_ROT_TOL, help="到位姿态误差阈值 rad")
    parser.add_argument(
        "--settle-timeout", type=float, default=DEFAULT_SETTLE_TIMEOUT, help="静止判定超时 s"
    )
    parser.add_argument(
        "--max-home-delta", type=float, default=DEFAULT_MAX_HOME_DELTA, help="复位允许的最大关节位移 rad"
    )
    parser.add_argument(
        "--max-joint-delta",
        type=float,
        default=DEFAULT_MAX_JOINT_DELTA,
        help="到位允许的最大关节位移 rad",
    )
    parser.add_argument(
        "--max-tcp-sweep",
        type=float,
        default=DEFAULT_MAX_TCP_SWEEP,
        help="关节空间插值下 TCP 允许的最大扫掠 m（防撞的粗略门槛）",
    )
    parser.add_argument("--check-only", action="store_true", help="只打印运动量预检，不动臂")
    args = parser.parse_args(argv)

    if args.no_goto and args.pose is not None:
        parser.error("--no-goto 与 --pose 只能二选一")
    if not args.no_goto and args.pose is None:
        parser.error("需要 --pose，或显式给 --no-goto")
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
    if args.hold_seconds < 0.0:
        parser.error("--hold-seconds 不能为负")
    if not 0.0 < args.max_hold_seconds:
        parser.error("--max-hold-seconds 必须为正数")
    if args.hold_settle_seconds < 0.0:
        parser.error("--hold-settle-seconds 不能为负")
    if not 0.0 < args.report_interval:
        parser.error("--report-interval 必须为正数")
    if not 0.0 < args.tol:
        parser.error("--tol 必须为正数")
    if not 0.0 < args.rot_tol:
        parser.error("--rot-tol 必须为正数")
    if not 0.0 < args.settle_timeout:
        parser.error("--settle-timeout 必须为正数")
    if not 0.0 < args.max_home_delta <= math.pi:
        parser.error("--max-home-delta 必须在 (0, π] rad")
    if not 0.0 < args.max_joint_delta <= math.pi:
        parser.error("--max-joint-delta 必须在 (0, π] rad")
    if not 0.0 < args.max_tcp_sweep:
        parser.error("--max-tcp-sweep 必须为正数")
    if args.pose is not None and abs(args.pose[4]) > math.pi / 2:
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
    return position, _rotation_angle(
        _zyx_matrix(target.rx, target.ry, target.rz),
        _zyx_matrix(actual.rx, actual.ry, actual.rz),
    )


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


def _tcp_sweep(arm, start_angles, end_angles, samples: int = 41) -> tuple[float, float]:
    """关节空间插值下的 TCP 扫掠。

    返回 (最大两点间距 m, 路径上离起点最远距离 m)；只是防撞的粗略指标，
    不是真实几何碰撞检测。
    """
    points = []
    for index in range(samples):
        ratio = index / (samples - 1)
        pose = arm.forward_kinematics(
            [
                start + (end - start) * ratio
                for start, end in zip(start_angles, end_angles)
            ]
        )
        points.append((pose.x, pose.y, pose.z))
    spread = 0.0
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            spread = max(spread, math.dist(points[i], points[j]))
    return spread, max(math.dist(points[0], point) for point in points)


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


def _plan_reset(arm, current_angles, args) -> bool:
    """打印复位运动量并做门槛检查。"""
    zero = [0.0] * NUM_JOINTS
    delta = max(abs(a - b) for a, b in zip(current_angles, zero))
    spread, reach = _tcp_sweep(arm, current_angles, zero)
    print(
        f"复位计划：关节最大位移 {delta:.3f} rad，"
        f"TCP 扫掠 最大两点间距 {spread * 1000:.1f} mm / 离起点最远 {reach * 1000:.1f} mm"
    )
    if delta > args.max_home_delta:
        print(
            f"拒绝复位：关节最大位移 {delta:.3f} rad 超过 --max-home-delta "
            f"{args.max_home_delta:.3f}",
            file=sys.stderr,
        )
        return False
    if spread > args.max_tcp_sweep:
        print(
            f"拒绝复位：TCP 扫掠 {spread * 1000:.1f} mm 超过 --max-tcp-sweep "
            f"{args.max_tcp_sweep * 1000:.1f} mm",
            file=sys.stderr,
        )
        return False
    return True


def _plan_target(arm, target, primary, current_angles, limits, args) -> list[float] | None:
    best = _solve_ik(arm, target, primary, current_angles, limits)
    if best is None:
        print("目标 IK 失败：多组初值都未收敛，目标可能不可达", file=sys.stderr)
        return None
    movement, solution, ik_pos, ik_rot, seed_index = best
    spread, reach = _tcp_sweep(arm, current_angles, solution)
    print(
        f"到位计划：解（初值 #{seed_index}）{_format_joints(solution)}  "
        f"IK 校验 位置 {ik_pos * 1000:.3f} mm，姿态 {ik_rot:.4f} rad"
    )
    print(
        f"          相对当前构型关节最大位移 {movement:.3f} rad，"
        f"TCP 扫掠 最大两点间距 {spread * 1000:.1f} mm / 离起点最远 {reach * 1000:.1f} mm"
    )
    if movement > args.max_joint_delta:
        print(
            f"拒绝运动：关节最大位移 {movement:.3f} rad 超过 --max-joint-delta "
            f"{args.max_joint_delta:.3f}",
            file=sys.stderr,
        )
        return None
    if spread > args.max_tcp_sweep:
        print(
            f"拒绝运动：TCP 扫掠 {spread * 1000:.1f} mm 超过 --max-tcp-sweep "
            f"{args.max_tcp_sweep * 1000:.1f} mm",
            file=sys.stderr,
        )
        return None
    return solution


def _stop_requested(args) -> bool:
    return bool(args.stop_file) and pathlib.Path(args.stop_file).exists()


def _hold(arm, target, args) -> bool:
    """保持使能并监控漂移。返回是否全程保持住。"""
    forever = args.hold_forever
    duration = args.max_hold_seconds if forever else args.hold_seconds
    if forever:
        print(
            f"\n开始保持（一直保持，直到 Ctrl+C / SIGTERM / 停止文件；"
            f"安全上限 {duration:.0f}s；位置环保持，不主动失能）..."
        )
    else:
        print(f"\n开始保持 {duration:.0f}s（Ctrl+C 提前结束；位置环保持，不主动失能）...")
    if args.hold_settle_seconds > 0:
        print(f"先稳定 {args.hold_settle_seconds:.1f}s 再开始计漂移（避免把末段整定算成漂移）...")
        settle_deadline = time.monotonic() + args.hold_settle_seconds
        while time.monotonic() < settle_deadline:
            if forever and _stop_requested(args):
                print("停止原因：稳定等待期间停止文件出现")
                print("保持结束：0.0s，未进入保持")
                return True
            time.sleep(0.05)
    start_pose = arm.get_pose()
    start_angles = arm.get_angles()
    start_time = time.monotonic()
    next_report = start_time
    max_drift = 0.0
    max_error = 0.0
    max_speed = 0.0
    max_temp = 0.0
    enabled_lost = 0
    samples = 0

    stopped_by = ""
    while True:
        elapsed = time.monotonic() - start_time
        if forever and _stop_requested(args):
            stopped_by = "停止文件出现"
            break
        pose = arm.get_pose()
        angles = arm.get_angles()
        velocities = arm.get_velocities()
        temperatures = arm.get_temperatures()
        enabled = [bool(motor._enabled) for motor in arm._motors]
        if not all(enabled):
            enabled_lost += 1
        drift = math.dist(
            (start_pose.x, start_pose.y, start_pose.z), (pose.x, pose.y, pose.z)
        )
        error = math.dist((target.x, target.y, target.z), (pose.x, pose.y, pose.z)) if target else 0.0
        max_drift = max(max_drift, drift)
        max_error = max(max_error, error)
        max_speed = max(max_speed, max(abs(value) for value in velocities))
        max_temp = max(max_temp, max(temperatures))
        samples += 1

        now = time.monotonic()
        if now >= next_report:
            print(
                f"  t={elapsed:5.1f}/{duration:.0f}s  误差 {error * 1000:6.3f} mm  "
                f"漂移 {drift * 1000:6.3f} mm  速度max {max(abs(v) for v in velocities):.3f}  "
                f"使能 {'全开' if all(enabled) else '部分丢失'}  温度max {max(temperatures):.1f}°C"
            )
            next_report = now + args.report_interval
            if not all(enabled):
                print("警告：检测到电机使能丢失，保持可能已失效", file=sys.stderr)
        if elapsed >= duration:
            stopped_by = "达到保持时长上限"
            break
        time.sleep(0.05)

    elapsed = time.monotonic() - start_time
    if stopped_by:
        print(f"停止原因：{stopped_by}")
    print(
        f"保持结束：{elapsed:.1f}s / {samples} 次采样  "
        f"误差 max {max_error * 1000:.3f} mm，漂移 max {max_drift * 1000:.3f} mm，"
        f"速度 max {max_speed:.3f} rad/s，温度 max {max_temp:.1f}°C，"
        f"使能丢失 {enabled_lost} 次"
    )
    hold_ok = enabled_lost == 0 and max_error <= args.tol
    print(f"保持判据：{'通过' if hold_ok else '不通过'}")
    return hold_ok


def _run(args, A7, Pose) -> int:
    from can_identity import resolve_arm

    try:
        arm = A7(
            side=args.side,
            interface_name=resolve_arm(args.can, args.side),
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
        limits = arm.get_joint_limits()
        target = Pose.from_list(list(args.pose)) if args.pose is not None else None

        print(f"CAN {args.can} / side={args.side} / 当前 TCP: {_pose_line(current_pose)}")
        print(f"当前关节: {_format_joints(current_angles)}")

        if not args.no_home and not _plan_reset(arm, current_angles, args):
            return EXIT_BAD_ARG

        if target is not None:
            # 复位后从零位解 IK；不复位则从当前构型解
            primary = (
                [0.0] * NUM_JOINTS
                if args.seed is None and not args.no_home
                else (list(args.seed) if args.seed is not None else list(current_angles))
            )
            plan_angles = [0.0] * NUM_JOINTS if not args.no_home else list(current_angles)
            solution = _plan_target(arm, target, primary, plan_angles, limits, args)
            if solution is None:
                return EXIT_BAD_ARG
            print(f"目标: {_pose_line(target)}")

        if args.check_only:
            print("--check-only：未使能、未运动")
            return EXIT_OK

        arm.enable()
        enabled = True
        arm.set_velocities([args.velocity] * NUM_JOINTS)
        arm.set_accelerations([args.acceleration] * NUM_JOINTS)
        print("已使能，开始执行...")

        if not args.no_home:
            print("复位中（关节空间回零）...")
            try:
                arm.home(blocking=True)
            except Exception as error:  # noqa: BLE001 - 运动失败需要急停
                print(f"复位运动失败：{error}", file=sys.stderr)
                try:
                    arm.emergency_stop()
                    print("已尝试软件急停", file=sys.stderr)
                except Exception as stop_error:  # noqa: BLE001
                    print(f"急停失败：{stop_error}", file=sys.stderr)
                return EXIT_MOTION
            if not _settle(arm, args.settle_timeout):
                print("复位后未静止", file=sys.stderr)
                return EXIT_NOT_SETTLED
            home_angles = arm.get_angles()
            home_error = max(abs(angle) for angle in home_angles)
            print(
                f"复位后关节离零最大 {home_error:.4f} rad：{_format_joints(home_angles)}"
            )
            if home_error > HOME_TOL:
                print(f"复位未到位（阈值 {HOME_TOL} rad）", file=sys.stderr)
                return EXIT_NOT_SETTLED

        if target is not None:
            current_angles = arm.get_angles()
            solution = _plan_target(
                arm,
                target,
                list(args.seed) if args.seed is not None else list(current_angles),
                current_angles,
                limits,
                args,
            )
            if solution is None:
                return EXIT_BAD_ARG
            print("运动中...")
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
            print(f"目标 TCP: {_pose_line(target)}")
            print(f"实测 TCP: {_pose_line(actual)}")
            print(
                f"到位误差: 位置 {position_error * 1000:.3f} mm，姿态 {rotation_error:.4f} rad"
            )
            if position_error > args.tol or rotation_error > args.rot_tol:
                print("超出阈值", file=sys.stderr)
                return EXIT_NOT_SETTLED

        if args.hold_forever or args.hold_seconds > 0:
            hold_ok = _hold(arm, target, args)
            return EXIT_OK if hold_ok else EXIT_NOT_SETTLED
        print("--hold-seconds 0：到位后立即失能")
        return EXIT_OK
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


def _raise_keyboard_interrupt(signum, frame):  # noqa: ARG001
    raise KeyboardInterrupt(f"signal {signum}")


def main(argv=None) -> int:
    args = _parse_args(argv)
    # 后台运行时被 SIGTERM 结束也要走 finally 失能，不能直接死掉
    for signal_name in ("SIGTERM", "SIGHUP"):
        signal_value = getattr(signal, signal_name, None)
        if signal_value is not None:
            try:
                signal.signal(signal_value, _raise_keyboard_interrupt)
            except (ValueError, OSError):
                pass

    try:
        from workspace_sdk import use_sdk
        use_sdk("arm")
        from linkerbot_arm import A7, Pose
    except ImportError as error:
        print(f"无法导入 linkerbot_arm：{error}", file=sys.stderr)
        print(
            "用 venv：source /opt/ros/jazzy/setup.bash && "
            "$PWD/.venvs/linkerbot-arm-jazzy/bin/python tools/home_goto_hold.py ...",
            file=sys.stderr,
        )
        return EXIT_CONNECT

    try:
        return _run(args, A7, Pose)
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        return EXIT_INTERRUPTED


if __name__ == "__main__":
    with runlog.session('home_goto_hold'):
        sys.exit(main())
