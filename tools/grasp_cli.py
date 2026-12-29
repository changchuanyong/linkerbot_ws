"""Command-line options and preflight validation for grasp_pipe."""

import argparse
import math
from pathlib import Path

import foundationpose_grasp
import grasp_camera
import plan_pipe_grasp as planner
from grasp_observations import DEFAULT_BELT_ROI_PX


def build_parser(description):
    p = argparse.ArgumentParser(description=description)
    foundationpose_grasp.add_arguments(p)
    grasp_camera.add_arguments(p)
    p.add_argument("--execute", action="store_true", help="允许真机执行；默认 dry-run")
    p.add_argument(
        "--abort-home",
        action="store_true",
        help="Ctrl-C/SIGHUP/SIGTERM 时，在未持有管件的前提下低速回到零关节位",
    )
    p.add_argument(
        "--abort-home-joints",
        nargs=7,
        type=float,
        default=[0.0] * 7,
        metavar=("J1", "J2", "J3", "J4", "J5", "J6", "J7"),
        help="abort-home 目标关节角（rad），默认全零",
    )
    p.add_argument(
        "--abort-home-step", type=float, default=0.08, help="abort-home 相邻关节路点最大步长（rad）"
    )
    p.add_argument(
        "--abort-home-velocity", type=float, default=0.03, help="abort-home 低速速度（rad/s）"
    )
    p.add_argument(
        "--abort-home-acceleration", type=float, default=1.0, help="abort-home 加速度（rad/s²）"
    )
    p.add_argument(
        "--abort-home-settle-timeout", type=float, default=2.0, help="abort-home 每段等待稳定的超时（s）"
    )
    p.add_argument("--camera-name", default="gemini")
    p.add_argument("--camera-frame", default="gemini_color_optical_frame")
    p.add_argument("--camera-timeout", type=float, default=10.0)
    p.add_argument(
        "--show-palm-preview",
        action="store_true",
        help="dry-run 时也显示交互式 palm pose 预览；--execute 会自动开启",
    )
    p.add_argument(
        "--belt-roi",
        nargs=4,
        type=int,
        metavar=("X_MIN", "Y_MIN", "X_MAX", "Y_MAX"),
        help=f"Belt ROI in RGB pixels, upper bounds excluded (640x480 default: {DEFAULT_BELT_ROI_PX})",
    )
    p.add_argument(
        "--start-state-csv",
        type=Path,
        default=None,
        help="手动拖拽记录 CSV；默认使用 log/field/ 中最新 left_arm_drag_state_*.csv",
    )
    p.add_argument(
        "--simplify-tolerance",
        type=float,
        default=0.015,
        help="CSV 回放轨迹简化容差，与 replay_drag_state.py 一致 (rad)",
    )
    p.add_argument(
        "--max-start-delta",
        type=float,
        default=0.6,
        help="当前姿态接入 CSV 最近采样点的最大关节差，与 replay_drag_state.py 一致 (rad)",
    )
    p.add_argument("--calibration", type=Path, default=planner.DEFAULT_CALIBRATION)
    p.add_argument("--library", type=Path, default=planner.DEFAULT_LIBRARY)
    p.add_argument("--object", type=Path, default=planner.DEFAULT_OBJECT)
    p.add_argument("--can", default="can_left_arm")
    p.add_argument("--side", choices=("left", "right"), default="left")
    p.add_argument("--hand-can", default="can_left_hand", help="O6 稳定接口名；左手为 can_left_hand")
    p.add_argument(
        "--hand-close-percent",
        nargs=6,
        type=float,
        default=[40.0, 7.0, 0.0, 0.0, 0.0, 0.0],
        metavar=("THUMB_FLEX", "THUMB_ABD", "INDEX", "MIDDLE", "RING", "PINKY"),
        help="O6 calibrated target percentages (default is official fist preset conversion)",
    )
    p.add_argument(
        "--hand-speed",
        type=int,
        default=100,
        help="O6 raw speed count, explicitly configured before closing",
    )
    p.add_argument(
        "--hand-timeout",
        type=float,
        default=60.0,
        help="seconds to wait for O6 target feedback; timeout blocks lift",
    )
    p.add_argument(
        "--tcp",
        nargs=3,
        type=float,
        default=[0.0, 0.0, 0.0],
        metavar=("DX", "DY", "DZ"),
        help="额外 SDK TCP 平移（米），相对 A7 最后一个 URDF link；默认零。library palm 安装变换会自动补偿",
    )
    p.add_argument(
        "--candidate-limit",
        type=int,
        default=10,
        help="动态场景首轮 IK 候选数；默认 10，0 表示直接搜索整个库",
    )
    p.add_argument(
        "--candidate-selection",
        choices=("diverse", "ranked"),
        default="diverse",
        help="候选筛选：diverse 分组姿态采样（默认）或 ranked 旧排序前缀",
    )
    p.add_argument(
        "--no-candidate-fallback",
        dest="candidate_fallback",
        action="store_false",
        default=True,
        help="首轮候选失败时不自动扩大到完整库；默认会自动扩大搜索",
    )
    p.add_argument(
        "--ik-shortlist-size",
        type=int,
        default=8,
        help="完成 pregrasp 粗筛后继续计算 grasp/lift IK 的候选数量（默认 8）",
    )
    p.add_argument(
        "--ik-early-stop",
        dest="ik_early_stop",
        action="store_true",
        default=True,
        help="按 library 优先级找到第一个完整 IK 候选后立即执行（默认开启）",
    )
    p.add_argument(
        "--ik-search-all",
        dest="ik_early_stop",
        action="store_false",
        help="关闭 IK 快速路径，先筛选完整 shortlist 后再按分数选择",
    )
    p.add_argument("--ik-workers", type=int, default=0, help="0/1 serial, 2+ offline IK workers")
    p.add_argument("--ik-batch-size", type=int, default=8)
    p.add_argument(
        "--dynamic-scene",
        dest="dynamic_scene",
        action="store_true",
        default=True,
        help="使用两帧 RGB-D 估计物体速度并预测抓取时刻位姿（默认开启）",
    )
    p.add_argument(
        "--static-scene",
        dest="dynamic_scene",
        action="store_false",
        help="只使用单帧 RGB-D 位姿，不进行运动预测",
    )
    p.add_argument(
        "--measure-conveyor-speed",
        action="store_true",
        help="只用 RGB-D/CAD 测量传送带速度；不连接 A7/O6、不做 IK、不运动",
    )
    p.add_argument(
        "--speed-monitor", action="store_true", help="测速后继续等待并测量后续管件；按 Ctrl-C 停止"
    )
    p.add_argument(
        "--motion-observation-interval",
        type=float,
        default=0.15,
        help="两帧 RGB-D 观测的目标时间间隔（秒）",
    )
    p.add_argument(
        "--max-motion-interval",
        type=float,
        default=2.0,
        help="动态测速允许的两帧最大 RGB-D 时间间隔（秒）",
    )
    p.add_argument(
        "--min-motion-speed-mm-s",
        type=float,
        default=5.0,
        help="低于该速度视为传送带停止，动态规划自动退化为静态目标（mm/s）",
    )
    p.add_argument(
        "--conveyor-axis",
        choices=("x", "y"),
        default="y",
        help="传送带在 A7 base 中的运动轴；现场已验证默认是 y",
    )
    p.add_argument(
        "--conveyor-direction",
        choices=(-1, 1),
        type=int,
        default=1,
        help="传送带沿该轴的方向，+1 或 -1；现场已验证默认是 +1",
    )
    p.add_argument(
        "--max-cross-axis-speed-mm-s",
        type=float,
        default=8.0,
        help="允许的 RGB-D 横向/竖向速度噪声上限（mm/s）",
    )
    p.add_argument(
        "--motion-prediction-horizon",
        type=float,
        default=1.20,
        help="从第二帧观测到预计 palm 接触时刻的预测时间（秒）",
    )
    p.add_argument(
        "--intercept-palm-x",
        type=float,
        default=None,
        help="拦截模式：base x 运动时让候选 palm 在 X 进入拦截区；base y 运动请改用 --intercept-palm-xy",
    )
    p.add_argument(
        "--intercept-palm-xy",
        nargs=4,
        type=float,
        default=None,
        metavar=("X_MIN", "X_MAX", "Y_MIN", "Y_MAX"),
        help="拦截模式：动态时使用 palm XY 进入区域；静态 t=0 时仅作参考；与 --intercept-palm-x 互斥",
    )
    p.add_argument(
        "--intercept-max-time",
        type=float,
        default=6.0,
        help="候选允许等待管道进入拦截区的最长时间（秒）",
    )
    p.add_argument(
        "--intercept-safety-margin",
        type=float,
        default=0.10,
        help="动态拦截在接近前保留的时间余量（秒）",
    )
    p.add_argument(
        "--intercept-late-tolerance",
        type=float,
        default=0.50,
        help="超过预计接触时刻后仍允许立即接近的宽限时间（秒）",
    )
    p.add_argument(
        "--max-object-speed", type=float, default=0.50, help="允许的最大视觉估计物体速度（m/s）"
    )
    p.add_argument(
        "--object-wait-timeout",
        type=float,
        default=20.0,
        help="机械臂到记录姿态后等待管道进入相机视野的最长时间（秒）",
    )
    p.add_argument(
        "--object-retry-interval",
        type=float,
        default=0.10,
        help="目标暂时不可见时重新采集 RGB-D 的间隔（秒）",
    )
    p.add_argument(
        "--object-edge-margin",
        type=float,
        default=12.0,
        help="CAD fit 前要求管道 bbox 离 belt ROI 边缘的最小像素距离",
    )
    p.add_argument("--pregrasp-distance", type=float, default=0.08)
    p.add_argument(
        "--lift-height",
        type=float,
        default=0.04,
        help="抓取后沿 base Z 抬升高度 (m，默认 0.04；dry-run 请先确认 IK)",
    )
    p.add_argument("--max-fit-rms-mm", type=float, default=3.5)
    p.add_argument(
        "--fast-resting-roll-deg",
        type=float,
        default=22.0,
        help="rgbd-fast 的 U009 已知静态放置 roll（默认 22°）",
    )
    p.add_argument(
        "--fast-yaw-offset-deg",
        type=float,
        default=180.0,
        help="rgbd-fast PCA 主轴到 U009 object X 轴的 yaw 修正（度；当前 U009 坐标系为 180°）",
    )
    p.add_argument(
        "--fast-yaw-hypothesis",
        choices=("auto", "configured", "alternate"),
        default="auto",
        help="rgbd-fast 的 PCA 180°方向：auto 动态首轮失败时自动尝试另一分支",
    )
    p.add_argument(
        "--fast-support-clearance-mm",
        type=float,
        default=1.0,
        help="rgbd-fast 将模型最低点放在传送带平面上方的余量（毫米）",
    )
    p.add_argument(
        "--fast-min-pca-ratio", type=float, default=1.15, help="rgbd-fast 轮廓主方向最小 PCA 特征值比"
    )
    p.add_argument("--max-joint-delta", type=float, default=0.20)
    p.add_argument("--velocity", type=float, default=0.08, help="current→pregrasp 关节速度上限（rad/s）")
    p.add_argument(
        "--acceleration", type=float, default=1.0, help="current→pregrasp 关节加速度上限（rad/s²）"
    )
    p.add_argument(
        "--approach-linear-velocity",
        type=float,
        default=0.05,
        help="pregrasp→grasp 与 grasp→lift 的 Cartesian 线速度（m/s）",
    )
    p.add_argument(
        "--approach-angular-velocity",
        type=float,
        default=0.30,
        help="pregrasp→grasp 与 grasp→lift 的角速度（rad/s）",
    )
    p.add_argument(
        "--approach-acceleration", type=float, default=0.15, help="Cartesian 线加速度（m/s²）"
    )
    p.add_argument(
        "--approach-angular-acceleration", type=float, default=0.20, help="Cartesian 角加速度（rad/s²）"
    )
    p.add_argument(
        "--approach-position-tolerance",
        type=float,
        default=0.006,
        help="Cartesian 接近/抬升阶段位置误差阈值（m，默认 6 mm）",
    )
    p.add_argument(
        "--approach-rotation-tolerance",
        type=float,
        default=0.05,
        help="Cartesian 接近/抬升阶段姿态误差阈值（rad）",
    )
    p.add_argument("--settle-timeout", type=float, default=4.0)
    p.add_argument(
        "--endpoint-error-grace-time",
        type=float,
        default=2.0,
        help="末端误差超限后保持使能并等待反馈回稳的时间（秒；0 表示立即停止）",
    )
    p.add_argument(
        "--position-tolerance",
        type=float,
        default=0.006,
        help="current→pregrasp 末端位置误差阈值（m，默认 6 mm）",
    )
    p.add_argument("--rotation-tolerance", type=float, default=0.04)
    p.add_argument("--joint-tolerance", type=float, default=0.04, help="每个关节分段到位误差上限 (rad)")
    return p


def parse_args(argv, description):
    p = build_parser(description)
    args = p.parse_args(argv)
    if args.belt_roi is not None:
        left, top, right, bottom = args.belt_roi
        if not (0 <= left < right and 0 <= top < bottom):
            p.error("--belt-roi requires 0 <= X_MIN < X_MAX and 0 <= Y_MIN < Y_MAX")
    # Match replay_drag_state's conservative operating envelope and reject bad
    # motion parameters before connecting to RGB-D/robot or starting IK work.
    if not 0.0 < args.velocity <= 0.3:
        p.error("--velocity 必须在 (0, 0.3] rad/s 内")
    if not 1.0 <= args.acceleration <= 2.0:
        p.error("--acceleration 必须在 [1, 2] rad/s² 内（A7 SDK 最小值为 1.0）")
    if not 0.0 < args.approach_linear_velocity <= 0.4:
        p.error("--approach-linear-velocity 必须在 (0, 0.4] m/s 内")
    if not 0.0 < args.approach_angular_velocity <= 3.0:
        p.error("--approach-angular-velocity 必须在 (0, 3] rad/s 内")
    if not 0.0 < args.approach_acceleration <= 1.0:
        p.error("--approach-acceleration 必须在 (0, 1] m/s² 内")
    if not 0.0 < args.approach_angular_acceleration <= 1.0:
        p.error("--approach-angular-acceleration 必须在 (0, 1] rad/s² 内")
    if not 0.0 < args.approach_position_tolerance <= 0.02:
        p.error("--approach-position-tolerance 必须在 (0, 0.02] m 内")
    if not 0.0 < args.approach_rotation_tolerance <= 0.3:
        p.error("--approach-rotation-tolerance 必须在 (0, 0.3] rad 内")
    if args.endpoint_error_grace_time < 0.0:
        p.error("--endpoint-error-grace-time 必须为非负数")
    if not 0.0 < args.max_joint_delta <= 0.2:
        p.error("--max-joint-delta 必须在 (0, 0.2] rad 内")
    if not 0.0 <= args.simplify_tolerance <= 0.05:
        p.error("--simplify-tolerance 必须在 [0, 0.05] rad 内")
    if not 0.0 < args.max_start_delta <= 0.8:
        p.error("--max-start-delta 必须在 (0, 0.8] rad 内")
    if args.candidate_limit < 0:
        p.error("--candidate-limit 必须为非负整数")
    if args.ik_shortlist_size <= 0:
        p.error("--ik-shortlist-size 必须为正整数")
    if not 0 <= args.ik_workers <= 32 or not 1 <= args.ik_batch_size <= 128:
        p.error("invalid IK pool size")
    if args.motion_observation_interval <= 0:
        p.error("--motion-observation-interval 必须为正数")
    if args.max_motion_interval <= 0:
        p.error("--max-motion-interval 必须为正数")
    if args.min_motion_speed_mm_s < 0:
        p.error("--min-motion-speed-mm-s 必须为非负数")
    if args.max_cross_axis_speed_mm_s < 0:
        p.error("--max-cross-axis-speed-mm-s 必须为非负数")
    if args.motion_prediction_horizon < 0:
        p.error("--motion-prediction-horizon 必须为非负数")
    if args.intercept_palm_x is not None and not math.isfinite(args.intercept_palm_x):
        p.error("--intercept-palm-x 必须为有限数")
    if args.intercept_palm_x is not None and args.intercept_palm_xy is not None:
        p.error("--intercept-palm-x 与 --intercept-palm-xy 只能选一个")
    if args.intercept_palm_xy is not None:
        x_min, x_max, y_min, y_max = args.intercept_palm_xy
        if not all(math.isfinite(value) for value in args.intercept_palm_xy):
            p.error("--intercept-palm-xy 必须为有限数")
        if not x_min < x_max or not y_min < y_max:
            p.error("--intercept-palm-xy 需要满足 X_MIN<X_MAX 且 Y_MIN<Y_MAX")
    if args.intercept_max_time <= 0:
        p.error("--intercept-max-time 必须为正数")
    if args.intercept_safety_margin < 0.0:
        p.error("--intercept-safety-margin 必须为非负数")
    if args.intercept_late_tolerance < 0.0:
        p.error("--intercept-late-tolerance 必须为非负数")
    if (
        args.intercept_palm_x is not None or args.intercept_palm_xy is not None
    ) and not args.dynamic_scene:
        p.error("--intercept-palm-x 需要动态场景；请去掉 --static-scene")
    if args.measure_conveyor_speed and args.perception not in ("rgbd-cad", "rgbd-fast"):
        p.error("--measure-conveyor-speed 必须配合 --perception rgbd-cad 或 rgbd-fast")
    if args.speed_monitor and not args.measure_conveyor_speed:
        p.error("--speed-monitor 必须配合 --measure-conveyor-speed")
    if args.measure_conveyor_speed and not args.dynamic_scene:
        p.error("--measure-conveyor-speed 需要动态场景的两帧观测；请去掉 --static-scene")
    if args.max_object_speed <= 0:
        p.error("--max-object-speed 必须为正数")
    if args.object_wait_timeout <= 0:
        p.error("--object-wait-timeout 必须为正数")
    if args.object_retry_interval <= 0:
        p.error("--object-retry-interval 必须为正数")
    if args.object_edge_margin < 0:
        p.error("--object-edge-margin 必须为非负数")
    for name in (
        "fast_resting_roll_deg",
        "fast_yaw_offset_deg",
        "fast_support_clearance_mm",
        "fast_min_pca_ratio",
    ):
        if not math.isfinite(float(getattr(args, name))):
            p.error(f"--{name.replace('_', '-')} 必须为有限数")
    if args.fast_support_clearance_mm < 0:
        p.error("--fast-support-clearance-mm 必须为非负数")
    if args.fast_min_pca_ratio < 1.0:
        p.error("--fast-min-pca-ratio 必须至少为 1.0")
    if not 0.0 < args.abort_home_step <= 0.2:
        p.error("--abort-home-step 必须在 (0, 0.2] rad 内")
    if not 0.0 < args.abort_home_velocity <= 0.1:
        p.error("--abort-home-velocity 必须在 (0, 0.1] rad/s 内")
    if not 1.0 <= args.abort_home_acceleration <= 2.0:
        p.error("--abort-home-acceleration 必须在 [1, 2] rad/s² 内")
    if not 0.0 < args.abort_home_settle_timeout:
        p.error("--abort-home-settle-timeout 必须为正")
    if len(args.abort_home_joints) != 7 or not all(math.isfinite(x) for x in args.abort_home_joints):
        p.error("--abort-home-joints 必须包含 7 个有限关节角")
    return args
