"""Select and solve U009 pregrasp, grasp and lift targets without commanding motion."""

import json
import math
import time

import numpy as np

import foundationpose_grasp
import goto_pose as goto
import ik_parallel
import plan_pipe_grasp as planner
from grasp_motion import classify_belt_motion, estimate_joint_motion_seconds


def get_pose_ik(arm, Pose, T, seed, limits):
    target = Pose.from_list(planner.pose_matrix_to_zyx(T))
    result = goto._solve_ik(arm, target, seed, seed, limits)
    return target, result


def nearest_cached_seed(target_matrix, cache, fallback):
    """Return a nearby pregrasp seed without querying the robot again.

    The grasp library is object-centric, so neighboring candidates usually
    have nearby palm positions. Reusing the closest solved pregrasp avoids
    restarting every IK solve from the same recorded arm posture.
    """
    if not cache:
        return list(fallback)
    target_position = np.asarray(target_matrix, dtype=float)[:3, 3]
    _, seed = min(cache, key=lambda item: float(np.linalg.norm(item[0] - target_position)))
    return list(seed)


def choose_foundationpose_orientation(
    arm, Pose, T_base_object, library, object_data, side, tcp_offset, current, limits, mode, probe_limit
):
    """Choose a FoundationPose orientation using a read-only A7 IK probe."""
    hypotheses = foundationpose_grasp.orientation_hypotheses(T_base_object, mode)
    if mode != "auto":
        return hypotheses[0][1], hypotheses[0][0], {hypotheses[0][0]: None}
    if not isinstance(probe_limit, int) or probe_limit <= 0:
        raise ValueError("--orientation-probe-limit must be a positive integer")
    ordered = sorted(
        library["candidates"],
        key=lambda c: (
            c["candidate_id"] not in set(library.get("recommended_candidate_ids", [])),
            not c.get("yaw_validation", {}).get("all_passed", False),
            -int(c.get("yaw_validation", {}).get("passed", 0)),
        ),
    )
    probe_candidates = ordered[:probe_limit]
    scores = {}
    examples = {}
    for name, hypothesis_pose in hypotheses:
        passed = 0
        passed_ids = []
        for candidate, T_palm, outward in planner.library_poses(
            hypothesis_pose, {**library, "candidates": probe_candidates}, object_data
        ):
            T_pre = T_palm.copy()
            T_pre[:3, 3] += 0.08 * outward
            target = Pose.from_list(
                planner.pose_matrix_to_zyx(planner.palm_to_sdk_tcp_pose(T_pre, side, tcp_offset))
            )
            try:
                arm.inverse_kinematics(target, current_angles=current)
            except Exception:  # noqa: BLE001 - one failed probe is expected
                continue
            passed += 1
            if len(passed_ids) < 5:
                passed_ids.append(candidate["candidate_id"])
        scores[name] = passed
        examples[name] = passed_ids
    print(
        "[orientation] IK probe:",
        json.dumps(
            {name: {"pregrasp_ok": scores[name], "examples": examples[name]} for name, _ in hypotheses},
            ensure_ascii=False,
        ),
        flush=True,
    )
    best_name = max((name for name, _ in hypotheses), key=lambda name: scores[name])
    if scores[best_name] == 0:
        position = np.asarray(T_base_object[:3, 3], dtype=float)
        raise RuntimeError(
            "FoundationPose raw/Ry180 orientation hypotheses both have zero "
            f"pregrasp IK solutions in the first {len(probe_candidates)} candidates; "
            "the target is not reachable with the current camera calibration, arm side, "
            f"or TCP. T_base_object origin={position.round(4).tolist()}"
        )
    print(f"[orientation] selected FoundationPose hypothesis={best_name}", flush=True)
    return dict(hypotheses)[best_name], best_name, scores


def palm_object_center_metrics(T_base_object, T_base_palm, object_data):
    """Return CAD-bounds center, palm origin, and their base-frame separation."""
    bounds = np.asarray(object_data["bounds_object_m"], dtype=float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
        raise ValueError("object bounds_object_m must be a finite 2x3 array")
    center_object = bounds.mean(axis=0)
    center_base = T_base_object[:3, :3] @ center_object + T_base_object[:3, 3]
    palm_base = np.asarray(T_base_palm, dtype=float)[:3, 3]
    palm_minus_center = palm_base - center_base
    distance_m = float(np.linalg.norm(palm_minus_center))
    return {
        "object_center_base_m": center_base.tolist(),
        "palm_origin_base_m": palm_base.tolist(),
        "palm_minus_center_base_m": palm_minus_center.tolist(),
        "distance_m": distance_m,
        "distance_mm": distance_m * 1000.0,
    }


def object_pose_from_library_palm(T_base_palm, candidate):
    """Recover the object pose represented by a library palm target."""
    T_object_palm = np.eye(4)
    T_object_palm[:3, :3] = planner.quat_wxyz_to_matrix(candidate["quaternion_object_wxyz"])
    T_object_palm[:3, 3] = np.asarray(candidate["position_object_m"], dtype=float)
    return np.asarray(T_base_palm, dtype=float) @ np.linalg.inv(T_object_palm)


def plan_library_grasp(
    args,
    arm,
    Pose,
    current,
    limits,
    T_base_object,
    library,
    object_data,
    motion_velocity=None,
    observed_object_pose=None,
):
    """Find a continuous pregrasp -> grasp -> lift IK solution.

    The object pose is supplied by the caller, so this function can be reused
    after a fresh RGB-D observation without restarting the robot or rebuilding
    the grasp library.  The two-stage search keeps the expensive full IK calls
    limited to candidates whose pregrasp is already reachable.
    """
    planning_started = time.monotonic()
    motion_velocity = (
        np.asarray(motion_velocity, dtype=float) if motion_velocity is not None else np.zeros(3)
    )
    # Classify motion from the configured conveyor-axis component instead of
    # the full 3-D norm.  This keeps a stopped belt in the static t=0 branch
    # even when the depth estimate jitters.
    velocity_classification = classify_belt_motion(args, motion_velocity)
    motion_is_real = velocity_classification["state"] == "moving"
    intersection_enabled = bool(getattr(args, "dynamic_scene", False)) and motion_is_real
    prediction_horizon = float(getattr(args, "motion_prediction_horizon", 0.0))
    intersection_tolerance = 0.12
    intercept_spatial_tolerance = 0.005
    intercept_palm_x = getattr(args, "intercept_palm_x", None)
    intercept_palm_xy = getattr(args, "intercept_palm_xy", None)
    if intercept_palm_x is not None and intercept_palm_xy is not None:
        raise ValueError("--intercept-palm-x 与 --intercept-palm-xy 只能选一个")
    intercept_x_range = None
    intercept_y_range = None
    if intercept_palm_xy is not None:
        values = np.asarray(intercept_palm_xy, dtype=float).reshape(-1)
        if values.shape != (4,) or not np.isfinite(values).all():
            raise ValueError("intercept_palm_xy must be finite [x_min,x_max,y_min,y_max]")
        x_min, x_max, y_min, y_max = map(float, values)
        if not x_min < x_max or not y_min < y_max:
            raise ValueError("intercept_palm_xy must satisfy x_min<x_max and y_min<y_max")
        intercept_x_range = (x_min, x_max)
        intercept_y_range = (y_min, y_max)
    elif intercept_palm_x is not None:
        intercept_palm_x = float(intercept_palm_x)
        if not math.isfinite(intercept_palm_x):
            raise ValueError("intercept_palm_x must be finite")
        intercept_x_range = (intercept_palm_x, intercept_palm_x)
    # The same command line is used for both belt states.  Once the measured
    # speed says the belt is static, ignore the dynamic interception corridor
    # and return to the normal full-library static search.
    intercept_mode = bool(intercept_x_range is not None and intersection_enabled)
    conveyor_axis = getattr(args, "conveyor_axis", "y")
    conveyor_direction = int(getattr(args, "conveyor_direction", 1))
    conveyor_axis_index = {"x": 0, "y": 1}[conveyor_axis]
    if conveyor_axis == "y" and intercept_palm_x is not None:
        raise ValueError(
            "传送带沿 base y 运动时，请用 --intercept-palm-xy 指定 x/y 拦截区域；"
            "--intercept-palm-x 只适用于 base x 运动"
        )
    # The range along the conveyor is used to compute contact time. The other
    # range is only an empirical reachability corridor and must never be the
    # sole reason to discard the whole ten-candidate portfolio.
    intercept_motion_range = intercept_y_range if conveyor_axis == "y" else intercept_x_range
    intercept_cross_range = intercept_x_range if conveyor_axis == "y" else intercept_y_range
    # Keep only the configured conveyor-axis component for interception. Small
    # RGB-D perpendicular components are measurement noise.
    intercept_velocity = motion_velocity.copy()
    if intercept_mode:
        if abs(float(intercept_velocity[conveyor_axis_index])) < 1e-5:
            raise RuntimeError(f"拦截模式要求传送带在 base {conveyor_axis} 方向有可测速度")
        intercept_velocity[:] = 0.0
        intercept_velocity[conveyor_axis_index] = motion_velocity[conveyor_axis_index]
        if conveyor_direction * intercept_velocity[conveyor_axis_index] <= 0.0:
            raise RuntimeError(
                f"拦截模式要求管道沿 base {'-' if conveyor_direction < 0 else '+'}"
                f"{conveyor_axis} 移动，当前速度={intercept_velocity[conveyor_axis_index]:.4f} m/s"
            )
    # In a moving scene, use the second measured frame for the first IK probe.
    # A fixed future horizon can move every candidate outside the workspace
    # before the arrival-time refinement has a chance to run.
    ik_object_pose = (
        np.asarray(observed_object_pose, dtype=float)
        if intersection_enabled and observed_object_pose is not None
        else np.asarray(T_base_object, dtype=float)
    )
    if ik_object_pose.shape != (4, 4) or not np.isfinite(ik_object_pose).all():
        raise ValueError("observed_object_pose/T_base_object must be a finite 4x4 transform")

    # Only moving targets are filtered by the interception window.
    intercept_plans = {}
    selection_candidates = list(library["candidates"])
    if intercept_mode:
        if intercept_motion_range is None:
            raise RuntimeError("动态拦截需要沿传送带方向的范围；请提供 --intercept-palm-xy")
        max_intercept_time = float(getattr(args, "intercept_max_time", 6.0))

        def build_intercept_pool(require_cross_range):
            pool = []
            plans = {}
            for candidate in library["candidates"]:
                candidate_id = candidate.get("candidate_id")
                current_palm = next(
                    planner.library_poses(
                        ik_object_pose, {**library, "candidates": [candidate]}, object_data
                    )
                )[1]
                current_axis = float(current_palm[conveyor_axis_index, 3])
                current_cross = float(current_palm[1 - conveyor_axis_index, 3])
                if (
                    require_cross_range
                    and intercept_cross_range is not None
                    and not intercept_cross_range[0] <= current_cross <= intercept_cross_range[1]
                ):
                    continue
                if (
                    conveyor_direction > 0
                    and current_axis > intercept_motion_range[1] + intersection_tolerance
                ):
                    continue
                if (
                    conveyor_direction < 0
                    and current_axis < intercept_motion_range[0] - intersection_tolerance
                ):
                    continue
                target_axis = min(
                    max(current_axis, intercept_motion_range[0]), intercept_motion_range[1]
                )
                contact_time = (target_axis - current_axis) / float(
                    intercept_velocity[conveyor_axis_index]
                )
                if contact_time < -intersection_tolerance or contact_time > max_intercept_time:
                    continue
                contact_time = max(0.0, contact_time)
                candidate_object_pose = np.asarray(ik_object_pose, dtype=float).copy()
                candidate_object_pose[:3, 3] += intercept_velocity * contact_time
                future_palm = next(
                    planner.library_poses(
                        candidate_object_pose, {**library, "candidates": [candidate]}, object_data
                    )
                )[1]
                future_xy = np.asarray(future_palm[:2, 3], dtype=float)
                if (
                    intercept_x_range is not None
                    and (conveyor_axis == "x" or require_cross_range)
                    and not (
                        intercept_x_range[0] - intercept_spatial_tolerance
                        <= future_xy[0]
                        <= intercept_x_range[1] + intercept_spatial_tolerance
                    )
                ):
                    continue
                if (
                    intercept_y_range is not None
                    and (conveyor_axis == "y" or require_cross_range)
                    and not (
                        intercept_y_range[0] - intercept_spatial_tolerance
                        <= future_xy[1]
                        <= intercept_y_range[1] + intercept_spatial_tolerance
                    )
                ):
                    continue
                pool.append(candidate)
                plans[candidate_id] = (candidate_object_pose, contact_time)
            return pool, plans

        selection_candidates, intercept_plans = build_intercept_pool(
            require_cross_range=intercept_cross_range is not None
        )
        if not selection_candidates and intercept_cross_range is not None:
            # The XY corridor is a practical reachability hint. If calibration
            # or the current object estimate puts every candidate just outside
            # its lateral edge, keep the time-axis constraint and let IK decide
            # instead of silently declaring the whole library impossible.
            selection_candidates, intercept_plans = build_intercept_pool(require_cross_range=False)
            print(
                "[intercept] 严格 XY 拦截区没有候选；已放宽横向边界，保留传送带方向和时间窗后再交给 IK",
                flush=True,
            )
        if not selection_candidates:
            raise RuntimeError(
                "library 中没有候选 palm 位姿能在当前 XY 拦截区和时间窗内到达；"
                "请检查拦截区域、传送带速度或 --intercept-max-time"
            )
        print(
            f"[intercept] pose pool={len(selection_candidates)}/"
            f"{len(library['candidates'])}；已先按 XY 区域和到达时间筛选，"
            "再选择首轮候选",
            flush=True,
        )
    recommended = set(library.get("recommended_candidate_ids", []))
    initial_limit = int(args.candidate_limit)
    initial_candidates = planner.select_grasp_candidates(
        selection_candidates,
        initial_limit,
        recommended,
        args.candidate_selection,
    )
    fallback_enabled = bool(getattr(args, "candidate_fallback", True)) and initial_limit > 0
    if fallback_enabled and len(initial_candidates) < len(selection_candidates):
        # Keep the first pass small for moving scenes, but retain the complete
        # interception-feasible tail so widening does not leave the XY region.
        ranked_tail = planner.select_grasp_candidates(selection_candidates, 0, recommended, "ranked")
        initial_ids = {candidate.get("candidate_id") for candidate in initial_candidates}
        cand = initial_candidates + [
            candidate for candidate in ranked_tail if candidate.get("candidate_id") not in initial_ids
        ]
    else:
        cand = initial_candidates
    print(
        f"[plan] initial shortlist={len(initial_candidates)}/{len(selection_candidates)} "
        f"(library={len(library['candidates'])}); "
        f"search pool={len(cand)}; pregrasp shortlist={args.ik_shortlist_size}; "
        f"selection={args.candidate_selection}; fallback={fallback_enabled}; "
        f"groups={json.dumps(planner.candidate_group_counts(initial_candidates), ensure_ascii=False)}",
        flush=True,
    )
    if intercept_mode:
        sign_text = "-" if conveyor_direction < 0 else "+"
        mode_text = f"moving {sign_text}{conveyor_axis}"
        if intercept_y_range is None:
            print(f"[intercept] {mode_text}；目标 palm x={intercept_x_range[0]:.3f} m", flush=True)
        else:
            region_role = "动态拦截筛选区"
            print(
                f"[intercept] {mode_text}；{region_role} "
                f"x=[{intercept_x_range[0]:.3f},{intercept_x_range[1]:.3f}] m；"
                f"y=[{intercept_y_range[0]:.3f},{intercept_y_range[1]:.3f}] m",
                flush=True,
            )
    # Keep the legacy reject fields for log consumers. Pool filtering runs before IK.
    diagnostics = {
        "tested": 0,
        "pregrasp_ik_fail": 0,
        "pregrasp_solved": 0,
        "pregrasp_seed_fallback": 0,
        "grasp_ik_fail": 0,
        "lift_ik_fail": 0,
        "full_ik_evaluated": 0,
        "over_joint_delta": 0,
        "intersection_refinements": 0,
        "intercept_time_reject": 0,
        "intercept_y_reject": 0,
        "early_stop": bool(args.ik_early_stop),
    }

    def shift_record(item, delta_t):
        """Move all candidate targets by the measured conveyor motion."""
        velocity = intercept_velocity if intercept_mode else motion_velocity
        delta = velocity * float(delta_t)
        shifted = dict(item)
        for name in ("T_pre", "T_palm", "T_lift"):
            shifted[name] = np.asarray(item[name], dtype=float).copy()
            shifted[name][:3, 3] += delta
        shifted["T_pre_tcp"] = planner.palm_to_sdk_tcp_pose(shifted["T_pre"], args.side, args.tcp)
        shifted["T_grasp_tcp"] = planner.palm_to_sdk_tcp_pose(shifted["T_palm"], args.side, args.tcp)
        shifted["T_lift_tcp"] = planner.palm_to_sdk_tcp_pose(shifted["T_lift"], args.side, args.tcp)
        return shifted

    def solve_full(item):
        """Solve grasp/lift after the pregrasp has been solved."""
        grasp_target, grasp_ik = get_pose_ik(arm, Pose, item["T_grasp_tcp"], item["q_pre"], limits)
        audit = getattr(args, "ik_stage_audit", None)
        if audit is not None:
            audit.append((item["candidate"]["candidate_id"] + ":grasp", grasp_ik))
        if grasp_ik is None:
            diagnostics["grasp_ik_fail"] += 1
            return None
        _, q_grasp, grasp_pe, grasp_re, _ = grasp_ik
        lift_target, lift_ik = get_pose_ik(arm, Pose, item["T_lift_tcp"], q_grasp, limits)
        if audit is not None:
            audit.append((item["candidate"]["candidate_id"] + ":lift", lift_ik))
        if lift_ik is None:
            diagnostics["lift_ik_fail"] += 1
            return None
        _, q_lift, lift_pe, lift_re, _ = lift_ik
        return grasp_target, q_grasp, grasp_pe, grasp_re, lift_target, q_lift, lift_pe, lift_re

    def refine_record(item):
        """Solve grasp/lift and align the target time with estimated arrival."""
        diagnostics["full_ik_evaluated"] += 1
        c = item["candidate"]
        solved = solve_full(item)
        if solved is None:
            return None
        (grasp_target, q_grasp, grasp_pe, grasp_re, lift_target, q_lift, lift_pe, lift_re) = solved

        # A fixed prediction horizon is only an initial guess.  For a moving
        # object, shift this candidate once so the object's predicted contact
        # time matches current->pregrasp->grasp travel time.
        if intersection_enabled:
            elapsed = time.monotonic() - planning_started
            travel_s = estimate_joint_motion_seconds(
                current, item["q_pre"], args.velocity
            ) + estimate_joint_motion_seconds(item["q_pre"], q_grasp, args.velocity)
            arrival_s = elapsed + travel_s
            target_s = float(item.get("contact_time_s", prediction_horizon))
            time_error = arrival_s - target_s
            if abs(time_error) > intersection_tolerance and math.isfinite(arrival_s):
                shifted = shift_record(item, time_error)
                shifted["contact_time_s"] = arrival_s
                pre_seed = item["q_pre"]
                pre_target, pre_ik = get_pose_ik(arm, Pose, shifted["T_pre_tcp"], pre_seed, limits)
                if pre_ik is not None:
                    _, q_pre, pre_pe, pre_re, _ = pre_ik
                    shifted["pre_target"] = pre_target
                    shifted["q_pre"] = q_pre
                    shifted["pre_delta"] = max(abs(a - b) for a, b in zip(current, q_pre))
                    shifted["pre_residual"] = float(pre_pe + 0.25 * pre_re)
                    shifted_solved = solve_full(shifted)
                    if shifted_solved is not None:
                        item = shifted
                        (
                            grasp_target,
                            q_grasp,
                            grasp_pe,
                            grasp_re,
                            lift_target,
                            q_lift,
                            lift_pe,
                            lift_re,
                        ) = shifted_solved
                        diagnostics["intersection_refinements"] += 1

        deltas = [
            item["pre_delta"],
            max(abs(a - b) for a, b in zip(item["q_pre"], q_grasp)),
            max(abs(a - b) for a, b in zip(q_grasp, q_lift)),
        ]
        if max(deltas) > args.max_joint_delta:
            diagnostics["over_joint_delta"] += 1
        score = sum(deltas) + float(grasp_pe + lift_pe)
        contact_time_s = float(item.get("contact_time_s", 0.0)) if intersection_enabled else 0.0
        contact_deadline = planning_started + contact_time_s if intersection_enabled else None
        return (
            score,
            c,
            item["T_pre"],
            item["T_palm"],
            item["T_lift"],
            item["pre_target"],
            grasp_target,
            lift_target,
            item["q_pre"],
            q_grasp,
            q_lift,
            deltas,
            contact_time_s,
            contact_deadline,
        )

    pregrasp_records = []
    pregrasp_seed_cache = []

    def prepare_pregrasp(c):
        # Shortlisting and fallback both draw from the already filtered pool.
        if intercept_mode:
            candidate_object_pose, contact_time_s = intercept_plans[c["candidate_id"]]
        else:
            candidate_object_pose, contact_time_s = ik_object_pose, 0.0

        pose_iter = planner.library_poses(
            candidate_object_pose, {**library, "candidates": [c]}, object_data
        )
        _, T_palm, outward = next(pose_iter)
        # First solve at the candidate-specific interception pose.  Without
        # interception mode this is the measured second-frame pose; the normal
        # moving-scene arrival-time refinement remains active below.
        T_pre = T_palm.copy()
        T_pre[:3, 3] += args.pregrasp_distance * outward
        T_lift = T_palm.copy()
        T_lift[:3, 3] += np.array([0.0, 0.0, args.lift_height])
        T_pre_tcp = planner.palm_to_sdk_tcp_pose(T_pre, args.side, args.tcp)
        T_grasp_tcp = planner.palm_to_sdk_tcp_pose(T_palm, args.side, args.tcp)
        T_lift_tcp = planner.palm_to_sdk_tcp_pose(T_lift, args.side, args.tcp)
        pre_zyx = planner.pose_matrix_to_zyx(T_pre_tcp)
        return {
            "candidate": c,
            "T_pre": T_pre,
            "T_palm": T_palm,
            "T_lift": T_lift,
            "T_pre_tcp": T_pre_tcp,
            "T_grasp_tcp": T_grasp_tcp,
            "T_lift_tcp": T_lift_tcp,
            "pre_zyx": pre_zyx,
            "pre_target": Pose.from_list(pre_zyx),
            "contact_time_s": contact_time_s,
        }

    def seed_for(record):
        return nearest_cached_seed(record["T_pre"], pregrasp_seed_cache, current)

    def serial_pregrasp(record, seed):
        return ik_parallel.solve_pregrasp(arm, record["pre_target"], seed, current, limits)

    # Keep the bounded first pass serial. Full searches and widened tails
    # may speculate, but grasp/lift and time refinement stay in the parent.
    serial_count = len(initial_candidates) if initial_limit > 0 else 0
    for record, (pre_ik, retried) in ik_parallel.ordered_pregrasps(
        args,
        cand,
        serial_count,
        prepare_pregrasp,
        seed_for,
        serial_pregrasp,
        current,
        limits,
        diagnostics,
    ):
        if getattr(args, "ik_audit", None) is not None:
            args.ik_audit.append((record["candidate"]["candidate_id"], pre_ik, bool(retried)))
        diagnostics["tested"] += 1
        if fallback_enabled and diagnostics["tested"] == len(initial_candidates) + 1:
            print(
                f"[plan] initial shortlist exhausted ({len(initial_candidates)}); "
                f"widening IK search to {len(cand)} candidates",
                flush=True,
            )
        if diagnostics["tested"] % 50 == 0:
            print(f"[plan] IK search progress: {diagnostics['tested']}/{len(cand)}", flush=True)
        if retried:
            diagnostics["pregrasp_seed_fallback"] += 1
        if pre_ik is None:
            diagnostics["pregrasp_ik_fail"] += 1
            continue
        _, q_pre, pre_pe, pre_re, _ = pre_ik
        diagnostics["pregrasp_solved"] += 1
        pregrasp_seed_cache.append((np.asarray(record["T_pre"][:3, 3], dtype=float), q_pre))
        pre_delta = max(abs(a - b) for a, b in zip(current, q_pre))
        record.update(q_pre=q_pre, pre_delta=pre_delta, pre_residual=float(pre_pe + 0.25 * pre_re))
        pregrasp_records.append(record)

        # The candidates are already ordered by the library's recommended and
        # validated priority. In the moving-scene path, stop as soon as one
        # complete candidate is available instead of solving the whole library.
        if args.ik_early_stop:
            early_row = refine_record(pregrasp_records[-1])
            if early_row is not None:
                planning_elapsed = time.monotonic() - planning_started
                print(
                    "[plan] early-stop: first complete pregrasp→grasp→lift "
                    f"candidate found after {diagnostics['tested']} pregrasp IK calls",
                    flush=True,
                )
                print(
                    "[plan] IK timing:",
                    json.dumps(
                        {
                            "seconds": round(planning_elapsed, 3),
                            "initial_candidate_count": len(initial_candidates),
                            "search_pool_count": len(cand),
                            "candidate_count": diagnostics["tested"],
                            "ik_workers": diagnostics["ik_workers"],
                            "speculative_pregrasps": diagnostics["speculative_pregrasps"],
                            "seed_replays": diagnostics["seed_replays"],
                            "pregrasp_ik_calls": diagnostics["tested"],
                            "fallback_enabled": fallback_enabled,
                            "full_ik_candidates": diagnostics["full_ik_evaluated"],
                            "total_ik_calls_upper_bound": diagnostics["tested"]
                            + 2 * diagnostics["full_ik_evaluated"],
                            "pregrasp_solved": diagnostics["pregrasp_solved"],
                            "pregrasp_seed_fallback": diagnostics["pregrasp_seed_fallback"],
                            "intersection_refinements": diagnostics["intersection_refinements"],
                            "intercept_time_reject": diagnostics["intercept_time_reject"],
                            "intercept_y_reject": diagnostics["intercept_y_reject"],
                            "early_stop": True,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
                return early_row, diagnostics, len(cand), planning_elapsed

    pregrasp_records.sort(
        key=lambda item: (
            item["pre_delta"] + item["pre_residual"],
            item["pre_delta"],
        )
    )
    ranked = []
    if not args.ik_early_stop:
        refinement_budget = min(args.ik_shortlist_size, len(pregrasp_records))
        for item in pregrasp_records:
            if ranked and len(ranked) >= refinement_budget:
                break
            refined = refine_record(item)
            if refined is not None:
                ranked.append(refined)

    planning_elapsed = time.monotonic() - planning_started
    print(
        "[plan] IK timing:",
        json.dumps(
            {
                "seconds": round(planning_elapsed, 3),
                "candidate_count": len(cand),
                "ik_workers": diagnostics["ik_workers"],
                "speculative_pregrasps": diagnostics["speculative_pregrasps"],
                "seed_replays": diagnostics["seed_replays"],
                "initial_candidate_count": len(initial_candidates),
                "pregrasp_ik_calls": diagnostics["tested"],
                "full_ik_candidates": diagnostics["full_ik_evaluated"],
                "total_ik_calls_upper_bound": diagnostics["tested"]
                + 2 * diagnostics["full_ik_evaluated"],
                "pregrasp_solved": diagnostics["pregrasp_solved"],
                "pregrasp_seed_fallback": diagnostics["pregrasp_seed_fallback"],
                "intersection_refinements": diagnostics["intersection_refinements"],
                "intercept_time_reject": diagnostics["intercept_time_reject"],
                "intercept_y_reject": diagnostics["intercept_y_reject"],
                "early_stop": False,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if not ranked:
        print("[plan] IK diagnostics:", json.dumps(diagnostics, ensure_ascii=False), flush=True)
        raise RuntimeError(
            "搜索过的 library 候选均未通过 pregrasp→grasp→lift 连续 IK；"
            "请检查目标位姿、臂侧、TCP、标定以及抓取库姿态"
        )
    ranked.sort(key=lambda x: x[0])
    return ranked[0], diagnostics, len(cand), planning_elapsed
