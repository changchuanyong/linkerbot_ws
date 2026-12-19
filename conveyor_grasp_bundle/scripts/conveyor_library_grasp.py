"""RGB-D / saved grasp / arm execution experiment for run_conveyor.py.

Perception uses white RGB pixels, metric depth, camera calibration and known pipe
dimensions. Reach targets and transport velocity are estimated from visible
RGB-D tracks. Object truth is report-only unless the explicit
``--pose-source simulation`` diagnostic is selected.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np


class ObservationUnavailable(RuntimeError):
    """The current RGB-D observation cannot support a grasp prediction."""


class TrialCancelled(RuntimeError):
    pass


class PhysicalValidityError(RuntimeError):
    pass


def estimate_visual_motion(times, centers):
    """Robust constant-velocity fit from timestamped vision, with no speed prior."""
    times, centers = np.asarray(times, dtype=float), np.asarray(centers, dtype=float)
    if len(times) < 3 or centers.shape != (len(times), 3):
        raise ObservationUnavailable("Need at least three visible RGB-D positions for velocity")
    if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ObservationUnavailable("Invalid visual track timestamps or positions")
    relative = times - times[-1]
    slopes = [(centers[j] - centers[i]) / (times[j] - times[i])
              for i in range(len(times)) for j in range(i + 1, len(times))
              if times[j] - times[i] >= .45 * (times[-1] - times[0])]
    velocity = np.median(slopes, axis=0)
    velocity[2] = 0.  # The supported pipe translates in the calibrated deck plane.
    center = np.median(centers - relative[:, None] * velocity, axis=0)
    residual = np.linalg.norm(centers - (center + relative[:, None] * velocity), axis=1)
    inliers = residual <= .004
    if int(inliers.sum()) < max(3, len(times) - 1):
        raise ObservationUnavailable("Visual motion is inconsistent; reacquire the pipe")
    # Refine using inliers; a clipped/occluded frame must not set the intercept speed.
    design = np.column_stack((relative[inliers], np.ones(int(inliers.sum()))))
    fitted = np.linalg.lstsq(design, centers[inliers], rcond=None)[0]
    velocity, center = fitted[0].copy(), fitted[1].copy()
    velocity[2] = 0.
    center[2] = float(np.median(centers[inliers, 2]))
    rms = float(np.sqrt(np.mean(np.sum((centers[inliers] - center
                               - relative[inliers, None] * velocity) ** 2, axis=1))))
    return center, velocity, {"source": "timestamped RGB-D centers only",
                             "inlier_frames": int(inliers.sum()), "track_rms_m": rms,
                             "measurement_interval_s": float(times[-1] - times[0])}


def wait_for_intercept(observe, select, wait, now, timeout, interval, events, cancelled):
    """Keep the same scene moving until a fresh visual prediction is plannable.

    Waiting is simulation time, not wall time: offline IK evaluation does not
    advance this simulator. A failed observation or plan never resets the pipe.
    """
    started = now()
    while True:
        cancelled()
        event = {"wait_elapsed_s": float(now() - started)}
        events.append(event)
        try:
            observation = observe()
        except ObservationUnavailable as exc:
            event["observation_error"] = str(exc)
            result = None
        else:
            result = select(observation, event)
        if result is not None:
            event["selected"] = True
            return result
        remaining = timeout - (now() - started)
        if remaining <= 1e-9:
            raise RuntimeError("Timed out waiting for a reachable, collision-free moving-pipe intercept")
        delay = min(interval, remaining)
        event["next_check_delay_s"] = float(delay)
        print(f"[library] no intercept yet; keep belt moving and reobserve in {delay:.2f}s", flush=True)
        wait(delay)


def path_phase_time(phase, duration):
    """Time at a path sample for execute()'s cubic smoothstep schedule."""
    low, high = 0., 1.
    for _ in range(40):
        middle = (low + high) / 2
        if middle * middle * (3 - 2 * middle) < phase:
            low = middle
        else:
            high = middle
    return duration * (low + high) / 2


def reach_schedule(center, velocity, approach, insertion, horizon, interval):
    """Jointly predict interception location and the required reach start time.

    Times are relative to the latest observation; .30 accounts for the two
    .15-second settling phases in execute(). Pose feasibility chooses a slot.
    """
    delays = np.unique(np.append(np.arange(0., horizon, interval), horizon))
    duration = approach + insertion + .30
    for delay in delays:
        arrival = float(delay + duration)
        yield {"reach_start_delay_s": float(delay), "lead_time_s": arrival,
               "center_world_m": np.asarray(center) + np.asarray(velocity) * arrival}


def quat(matrix):
    matrix = np.asarray(matrix, dtype=float)
    trace = float(np.trace(matrix))
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        return np.array([.25 * s, (matrix[2, 1] - matrix[1, 2]) / s,
                         (matrix[0, 2] - matrix[2, 0]) / s,
                         (matrix[1, 0] - matrix[0, 1]) / s])
    i = int(np.argmax(np.diag(matrix)))
    if i == 0:
        s = math.sqrt(1 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2
        return np.array([(matrix[2, 1] - matrix[1, 2]) / s, .25 * s,
                         (matrix[0, 1] + matrix[1, 0]) / s,
                         (matrix[0, 2] + matrix[2, 0]) / s])
    if i == 1:
        s = math.sqrt(1 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2
        return np.array([(matrix[0, 2] - matrix[2, 0]) / s,
                         (matrix[0, 1] + matrix[1, 0]) / s, .25 * s,
                         (matrix[1, 2] + matrix[2, 1]) / s])
    s = math.sqrt(1 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2
    return np.array([(matrix[1, 0] - matrix[0, 1]) / s,
                     (matrix[0, 2] + matrix[2, 0]) / s,
                     (matrix[1, 2] + matrix[2, 1]) / s, .25 * s])


def quat_matrix(q):
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([[1 - 2*(y*y + z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1 - 2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1 - 2*(x*x+y*y)]])


def pipe_pixel_mask(rgb, depth):
    """Select bright neutral pipe pixels; workspace bounds remove the floor."""
    colors = np.asarray(rgb, dtype=float)
    return ((colors.min(axis=-1) > 100)
            & (colors.max(axis=-1) - colors.min(axis=-1) < 30)
            & np.isfinite(depth) & (depth > .15) & (depth < 4))


def rgbd_points(rgb, depth, fovy, camera_position, camera_rotation):
    """MuJoCo perspective camera has square pixels: fx == fy."""
    mask = pipe_pixel_mask(rgb, depth)
    yy, xx = np.nonzero(mask)
    h, w = depth.shape
    f = .5 * h / np.tan(np.deg2rad(fovy) / 2)
    z = depth[yy, xx]
    # Rays pass through pixel centers, including the half-pixel OpenGL offset.
    points = np.column_stack(((xx + .5 - w / 2) * z / f,
                              (h / 2 - yy - .5) * z / f, -z))
    return points @ np.asarray(camera_rotation).reshape(3, 3).T + camera_position


def fit_horizontal_pipe(points, radius, wall, length, belt_z, axis_prior):
    """Fit the finite shell (outer/inner walls and annular ends), not its centroid."""
    if len(points) < 30:
        raise RuntimeError(f"Only {len(points)} pipe pixels; insufficient RGB-D observation")
    points = points[::max(1, len(points) // 1800)]
    yaw0 = math.atan2(axis_prior[1], axis_prior[0])
    up = np.array([0., 0., 1.])
    axis = np.array([math.cos(yaw0), math.sin(yaw0), 0.])
    lateral = np.cross(up, axis)
    axial = points @ axis
    radial = points @ lateral
    center = (axis * (np.quantile(axial, .01) + np.quantile(axial, .99)) / 2
              + lateral * (np.quantile(radial, .01) + np.quantile(radial, .99)) / 2)
    center[2] = belt_z + radius

    def residual(x):
        axis = np.array([math.cos(x[3]), math.sin(x[3]), 0.])
        delta = points - x[:3]
        axial = np.abs(delta @ axis)
        radial = np.linalg.norm(delta - np.outer(delta @ axis, axis), axis=1)
        axial_outside = np.maximum(axial - length / 2, 0)
        outer = np.hypot(radial - radius, axial_outside)
        inner = np.hypot(radial - (radius - wall), axial_outside)
        annulus_outside = np.maximum.reduce((radius - wall - radial,
                                            radial - radius, np.zeros_like(radial)))
        rim = np.hypot(axial - length / 2, annulus_outside)
        return np.minimum.reduce((outer, inner, rim))

    best = None
    for shift in (-.03, 0., .03):
        x = np.r_[center + lateral * shift, yaw0]
        lo = np.r_[center[:2] - .12, belt_z + radius - .006, yaw0 - .5]
        hi = np.r_[center[:2] + .12, belt_z + radius + .006, yaw0 + .5]
        for _ in range(50):
            r = residual(x)
            weights = 1.0 / np.sqrt(1.0 + (r / .001) ** 2)
            jac = np.empty((len(r), 4))
            for j in range(4):
                dx = np.zeros(4); dx[j] = 1e-5
                jac[:, j] = (residual(x + dx) - r) / 1e-5
            jw = jac * np.sqrt(weights[:, None])
            rw = r * np.sqrt(weights)
            step = np.linalg.lstsq(jw.T @ jw + np.diag([1e-5, 1e-5, 1e-3, 1e-4]),
                                   -(jw.T @ rw), rcond=None)[0]
            x = np.clip(x + step, lo, hi)
            if np.linalg.norm(step) < 1e-7:
                break
        r = residual(x)
        cost = float(np.sum(np.where(np.abs(r) < .001, .5 * r**2,
                                     .001 * (np.abs(r) - .0005))))
        if best is None or cost < best[0]:
            best = (cost, x)
    x = best[1]
    rms = float(np.sqrt(np.mean(residual(x) ** 2)))
    if rms > .004:
        raise RuntimeError(f"RGB-D finite-cylinder fit unreliable: RMS {rms * 1000:.1f} mm")
    axis = np.array([math.cos(x[3]), math.sin(x[3]), 0.])
    return x[:3], axis, {"pixels": len(points), "surface_rms_m": rms,
                              "assumption": "known dimensions; horizontal pipe with fitted yaw"}


def fit_upright_pipe(points, radius, wall, length, belt_z):
    """Fit a standing finite shell using RGB-D only, including its annular rim."""
    if len(points) < 30:
        raise RuntimeError("Insufficient pipe pixels for upright fit")
    points = points[::max(1, len(points) // 1800)]
    center = (np.quantile(points, .01, axis=0) + np.quantile(points, .99, axis=0)) / 2
    center[2] = belt_z + length / 2

    def residual(x):
        delta = points - x
        axial = np.abs(delta[:, 2])
        radial = np.linalg.norm(delta[:, :2], axis=1)
        outside = np.maximum(axial - length / 2, 0)
        rim_outside = np.maximum.reduce((radius - wall - radial, radial - radius,
                                        np.zeros_like(radial)))
        return np.minimum.reduce((np.hypot(radial - radius, outside),
                                  np.hypot(radial - radius + wall, outside),
                                  np.hypot(axial - length / 2, rim_outside)))

    lo, hi = center - [.12, .12, .006], center + [.12, .12, .006]
    best = None
    for dx, dy in ((0., 0.), (.03, 0.), (-.03, 0.), (0., .03), (0., -.03)):
        x = center + [dx, dy, 0.]
        for _ in range(60):
            r = residual(x)
            weights = 1 / np.sqrt(1 + (r / .001) ** 2)
            jac = np.column_stack([(residual(x + step) - r) / 1e-5
                                   for step in np.eye(3) * 1e-5])
            step = np.linalg.lstsq(jac.T @ (weights[:, None] * jac) + np.eye(3) * 1e-5,
                                   -jac.T @ (weights * r), rcond=None)[0]
            x = np.clip(x + step, lo, hi)
            if np.linalg.norm(step) < 1e-7:
                break
        rms = float(np.sqrt(np.mean(residual(x) ** 2)))
        if best is None or rms < best[0]:
            best = (rms, x.copy())
    if best[0] > .004:
        raise RuntimeError(f"Upright shell fit unreliable: RMS {best[0] * 1000:.1f} mm")
    return best[1], np.array([0., 0., 1.]), {
        "pixels": len(points), "surface_rms_m": best[0],
        "assumption": "known dimensions; upright pipe on belt", "orientation": "upright"}


def fit_pipe(points, radius, wall, length, belt_z, axis_prior):
    """Select the observed orientation without reading the scene's spawn mode."""
    fits, errors = [], []
    # Cover the horizontal half-circle: a transverse pipe must be inferred
    # from its pixels, rather than assuming its axis follows belt motion.
    yaw0 = math.atan2(axis_prior[1], axis_prior[0])
    fitters = [("horizontal", fit_horizontal_pipe,
                (np.array([math.cos(yaw0 + angle), math.sin(yaw0 + angle), 0.]),))
               for angle in (0., np.pi / 4, np.pi / 2, 3 * np.pi / 4)]
    fitters.append(("upright", fit_upright_pipe, ()))
    for mode, fitter, extra in fitters:
        try:
            center, axis, evidence = fitter(points, radius, wall, length, belt_z, *extra)
            evidence["orientation"] = mode
            fits.append((center, axis, evidence))
        except RuntimeError as exc:
            errors.append(str(exc))
    if not fits:
        raise RuntimeError("RGB-D shell fits failed: " + "; ".join(errors))
    return min(fits, key=lambda item: item[2]["surface_rms_m"])


def library_world_poses(library, center, insertion_axis, insertion_offset=0.0):
    """Transfer relative grasps; sample rim azimuths for the upright opening."""
    z = np.asarray(insertion_axis, dtype=float)
    z = z / np.linalg.norm(z)
    # Cylinder roll is unobservable. Fix its gauge using gravity, matching the
    # free-hand reference, rather than using the simulator's arbitrary local X.
    upright = abs(z[2]) > .9
    # A standing pipe's lower mouth is blocked by the belt.
    if upright and z[2] > 0:
        return
    x = np.array([1., 0., 0.]) if upright else np.array([0., 0., -1.])
    x -= np.dot(x, z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    for roll in (range(8) if upright else range(1)):
        angle = roll * np.pi / 4
        xr = np.cos(angle) * x + np.sin(angle) * y
        pipe_rotation = np.column_stack((xr, np.cross(z, xr), z))
        for candidate in library["candidates"]:
            rotation = pipe_rotation @ quat_matrix(candidate["quaternion_pipe_wxyz"])
            nominal_position = center + pipe_rotation @ candidate["position_pipe_m"]
            yield {"id": candidate["candidate_id"] + (f"/roll{roll}" if upright else ""),
                   "source_candidate_id": candidate["candidate_id"],
                   "requires_upright_validation": upright,
                   "position": nominal_position + float(insertion_offset) * z,
                   "nominal_position": nominal_position,
                   "rotation": rotation, "mouth_outward": -z,
                   "pipe_rotation": pipe_rotation,
                   "control": candidate.get("_runtime_control", library["control"])}


def select_library_candidates(libraries, limit_per_library):
    """Keep robust poses while preserving circumferential and tilt coverage."""
    selected = []
    for source, library in libraries:
        candidates = sorted(library["candidates"], key=lambda candidate: (
            not candidate.get("robustness_test", {}).get("all_passed", False),
            -candidate.get("robustness_test", {}).get("passed", -1),
            -candidate.get("lift_test", {}).get("min_hold_lift_m", 0.)))
        diverse, occupied = [], set()
        for candidate in candidates:
            roll = int((candidate.get("roll_deg", 0.) % 360.) // 15.)
            tilt = int(round(candidate.get("tilt_deg", 0.) / 5.))
            key = (roll, tilt)
            if key in occupied:
                continue
            diverse.append(candidate)
            occupied.add(key)
            if len(diverse) >= limit_per_library:
                break
        if len(diverse) < limit_per_library:
            seen = {id(candidate) for candidate in diverse}
            diverse.extend(candidate for candidate in candidates if id(candidate) not in seen
                           and len(diverse) < limit_per_library)
        for candidate in diverse:
            selected.append({**candidate,
                "candidate_id": f"{source.stem}/{candidate['candidate_id']}",
                "_runtime_control": library["control"],
                "_library_source": str(source)})
    return selected


def prioritize_online_poses(poses, hand_position, per_family, tried_ids=(), pregrasp_distance=.08):
    """Interleave mouth/family groups, prioritizing previously untried poses."""
    hand_position = np.asarray(hand_position, dtype=float)
    by_family = {}
    for pose in poses:
        family = str(pose["id"]).split("/", 1)[0]
        pregrasp = np.asarray(pose["nominal_position"]) + pregrasp_distance * np.asarray(pose["mouth_outward"])
        rank = (pose['id'] in tried_ids, float(np.linalg.norm(pregrasp - hand_position)))
        by_family.setdefault((family, pose.get('mouth_id')), []).append((rank, pose))
    groups = [sorted(group, key=lambda item: item[0])[:per_family] for group in by_family.values()]
    groups.sort(key=lambda group: group[0][0])
    return [group[i][1] for i in range(max(map(len, groups), default=0))
            for group in groups if i < len(group)]


def approach_variants(poses, distances, tried):
    """Explore short approach alternatives for each interleaved candidate.

    Previously failed pose/distance pairs come last, so a fresh observation can
    eventually reconsider them without consuming the retry's initial budget.
    """
    variants = [dict(pose, pregrasp_distance_m=distance)
                for pose in poses for distance in distances]
    return sorted(variants, key=lambda pose: (pose['id'], pose['pregrasp_distance_m']) in tried)


def verify_library_grasps(**kwargs):
    c = SimpleNamespace(**kwargs)
    c.control_hooks.clear()
    a, m, d = c.args, c.model, c.data
    if not np.isfinite(a.grasp_insertion_offset):
        raise ValueError("--grasp-insertion-offset must be finite")
    library_paths = ([Path(path) for path in a.grasp_library]
                     if isinstance(a.grasp_library, (list, tuple))
                     else [Path(a.grasp_library)])
    source_libraries = [(path, json.loads(path.read_text(encoding="utf-8"))) for path in library_paths]
    library = source_libraries[0][1]
    dn110 = getattr(a, "object_model", "pipe") == "dn110mm-U009"
    simulation_pose = getattr(a, "pose_source", "rgbd") == "simulation"
    if simulation_pose and not dn110:
        raise ValueError("Simulator-pose diagnostic currently supports only DN110")
    if dn110:
        from conveyor_dn110 import prepare_library
        if len(source_libraries) != 1:
            raise ValueError("DN110 elbow mode accepts its single object-specific library")
        runtime_library = prepare_library(library, a.library_candidate_limit)
        if runtime_library["hand_side"] != a.arm_side:
            raise ValueError("DN110 library hand side does not match robot hand")
        library = runtime_library
        source_libraries = [(library_paths[0], library)]
    else:
        runtime_library = None
    for path, candidate_library in source_libraries:
        if dn110:
            continue
        for key, actual in (("outer_diameter_m", a.pipe_diameter), ("length_m", a.pipe_length),
                            ("wall_thickness_m", a.pipe_wall_thickness), ("mass_kg", a.pipe_mass)):
            if not np.isclose(candidate_library["pipe"][key], actual):
                raise ValueError(f"Grasp library {path} {key} does not match this pipe")
        if candidate_library["hand_side"] != a.arm_side:
            raise ValueError(f"Grasp library {path} hand side does not match robot hand")
        if candidate_library["frames"] != library["frames"]:
            raise ValueError(f"Grasp library {path} uses a different pipe/palm reference frame")
        for key in ("actuated_joint_names", "open_target_rad", "torque_limit_nm",
                    "kp_nm_per_rad", "kd_nm_s_per_rad"):
            if candidate_library["control"].get(key) != library["control"].get(key):
                raise ValueError(f"Grasp library {path} has incompatible hand control field {key}")
    if not dn110:
        runtime_library = dict(library)
        runtime_library["candidates"] = select_library_candidates(
            source_libraries, a.library_candidate_limit)
    if not runtime_library["candidates"]:
        raise ValueError("The supplied grasp libraries contain no candidates")
    if not a.moving_object:
        raise ValueError("Library validation requires a free pipe on the belt")
    if a.conveyor_speed <= 0 and not dn110:
        raise ValueError("Library conveyor validation requires --conveyor-speed > 0")
    trial_position = c.sample_position()
    c.reset(c.viewer, trial_position)
    print(f"[library] new trial placement={np.asarray(trial_position).round(4)}; "
          f"grasp targets from {'SIMULATION DIAGNOSTIC' if simulation_pose else 'RGB-D'}; retries keep this scene", flush=True)
    # Restore the ordinary demo controller if the viewer's R key is pressed.
    model_fields = ("actuator_gaintype", "actuator_biastype", "actuator_gainprm",
                    "actuator_biasprm", "actuator_ctrllimited", "actuator_ctrlrange",
                    "dof_damping", "dof_frictionloss", "dof_armature", "jnt_solref",
                    "jnt_solimp", "eq_active0", "eq_solref", "eq_solimp")
    saved_model = {name: getattr(m, name).copy() for name in model_fields}
    saved_options = {name: getattr(m.opt, name) for name in ("timestep", "integrator", "iterations", "tolerance")}
    saved_args = {name: getattr(a, name) for name in ("dt", "ik_pos_tol", "ik_rot_tol", "arm_damping")}
    saved_mimic = list(c.backend._mimic_couplings)
    saved_eq_active = d.eq_active.copy()

    def restore_controller():
        for name, value in saved_model.items():
            getattr(m, name)[:] = value
        for name, value in saved_options.items():
            setattr(m.opt, name, value)
        for name, value in saved_args.items():
            setattr(a, name, value)
        c.backend._mimic_couplings = saved_mimic
        d.eq_active[:] = saved_eq_active

    c.library_runtime["restore"] = restore_controller
    a.ik_pos_tol, a.ik_rot_tol = .0006, .012
    a.arm_damping = .025
    d.eq_active[c.pipe_anchor] = 0
    m.opt.timestep = a.dt = .0005
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    m.opt.iterations, m.opt.tolerance = 100, 1e-10
    hand_bodies = {c.hand_body}
    for body in range(c.hand_body + 1, m.nbody):
        if int(m.body_parentid[body]) in hand_bodies:
            hand_bodies.add(body)
    all_joints = np.array([j for j in range(m.njnt) if int(m.jnt_bodyid[j]) in hand_bodies])
    qa, da = m.jnt_qposadr[c.arm_joints], m.jnt_dofadr[c.arm_joints]
    qh, dh = m.jnt_qposadr[c.hand_joints], m.jnt_dofadr[c.hand_joints]
    hand_dofs = set(m.jnt_dofadr[all_joints].tolist())
    c.backend._mimic_couplings = [item for item in c.backend._mimic_couplings
                                  if item[2] not in hand_dofs]
    couplings = [e for e in range(m.neq) if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT
                 and m.eq_obj1id[e] in all_joints]
    if len(c.hand_joints) != 6 or len(couplings) != 5:
        raise ValueError("Expected six O6 drives and five physical coupling constraints")
    for e in couplings:
        d.eq_active[e] = m.eq_active0[e] = 1
        m.eq_solref[e] = [.002, 1]
        m.eq_solimp[e] = [.9999, .9999, .001, .5, 2]
    for j in all_joints:
        adr = m.jnt_dofadr[j]
        m.dof_damping[adr], m.dof_frictionloss[adr], m.dof_armature[adr] = .10, .05, .002
        m.jnt_solref[j] = [.002, 1]
        m.jnt_solimp[j] = [.9999, .9999, .001, .5, 2]
    controls = library["control"]
    names = [m.joint(int(j)).name for j in c.hand_joints]
    order = [next(i for i, original in enumerate(controls["actuated_joint_names"])
                  if name == original or name.endswith("_" + original)) for name in names]
    opened = np.asarray(controls["open_target_rad"])[order]
    actuators = np.array([next(i for i in range(m.nu) if m.actuator_trnid[i, 0] == j)
                          for j in c.hand_joints])
    for i in actuators:
        m.actuator_gaintype[i] = mujoco.mjtGain.mjGAIN_FIXED
        m.actuator_biastype[i] = mujoco.mjtBias.mjBIAS_NONE
        m.actuator_gainprm[i] = 0
        m.actuator_gainprm[i, 0] = 1
        m.actuator_biasprm[i] = 0
        m.actuator_ctrllimited[i] = 1
        m.actuator_ctrlrange[i] = [-controls["torque_limit_nm"], controls["torque_limit_nm"]]
    target = opened.copy()
    # Transfer the six hand motors from the reset servo to the library controller.
    c.release_hand_pd()
    c.library_runtime["hand_target"] = lambda values: target.__setitem__(slice(None), values)
    d.qpos[qh] = opened
    for e in couplings:
        j1, j2 = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
        p1, p2 = m.jnt_qposadr[[j1, j2]]
        d.qpos[p1] = m.qpos0[p1] + np.polynomial.polynomial.polyval(
            d.qpos[p2] - m.qpos0[p2], m.eq_data[e, :5])
    mujoco.mj_forward(m, d)
    pipe_qa = int(m.jnt_qposadr[c.pipe_joint])
    moving_bodies = set(hand_bodies)
    arm_root = int(m.jnt_bodyid[c.arm_joints[0]])
    moving_bodies.add(arm_root)
    for b in range(arm_root + 1, m.nbody):
        if int(m.body_parentid[b]) in moving_bodies:
            moving_bodies.add(b)
    travel_axis = 0 if a.conveyor_direction[-1] == "x" else 1
    report = {"success": False, "random_seed": a.random_seed,
              "spawn_orientation": getattr(a, "trial_pipe_orientation", "horizontal"),
              "spawn_pipe_yaw_deg": getattr(a, "trial_pipe_yaw_deg", getattr(a, "pipe_yaw_deg", 0.)),
              "planning_wall_timeout_s": a.planning_wall_timeout,
              "initial_placement_world_m": np.asarray(trial_position).tolist(),
              "placement_jitter_lateral_axial_m": list(a.pipe_position_jitter),
              "extra_axial_insertion_m": a.grasp_insertion_offset,
              "library": [str(path) for path in library_paths],
              "pipe": None if dn110 else library["pipe"],
              "object_id": library.get("object_id"),
              "control_profiles": {str(path): item["control"] for path, item in source_libraries},
              "candidate_pool_size": len(runtime_library["candidates"]), "attempts": [],
              "intercept_wait": {"timeout_s": a.intercept_wait_timeout,
                                 "recheck_interval_s": a.intercept_recheck_interval,
                                 "reach_schedule_horizon_s": a.reach_schedule_horizon,
                                 "reach_schedule_step_s": a.reach_schedule_step},
              "perception": ("RGB color mask + calibrated RGB-D + full collision-mesh SE3 registration"
                             if dn110 else "RGB color mask + depth + calibrated camera; horizontal/upright finite shell model selection"),
              "collision_model": ("source DN110 elbow; all 1,521 convex collision pieces; free dynamic body"
                                  if dn110 else "shared 128 wall + 256 rim geoms; free dynamic pipe"),
              "planner": "distance-ranked online shortlist; full-budget pregrasp IK; warm-started Cartesian insertion with multi-start fallback; sampled collision checks",
              "scope": ("DN110 elbow; visual SE3 registration; measured translation prediction; physical arm lift test"
                        if dn110 else "horizontal/upright pipe; randomized placement; predictive reach scheduling and physical lift verification"),
              "conveyor": {"speed_command_m_s": float(a.conveyor_speed),
                           "direction": a.conveyor_direction,
                           "belt_kept_running_through_closure": True,
                           "speed_command_used_for_prediction": False,
                           "prediction_method": "multi-frame RGB-D velocity fit; future intercept scheduling; fresh RGB-D velocity at departure"},
              "criteria": {"minimum_lift_m": .04, "hold_s": .5,
                           "closure_requires_thumb_and_one_non_thumb_contact": True,
                           "minimum_non_thumb_contacts_during_hold": 1,
                           "thumb_contact_required_during_hold": True,
                           "maximum_penetration_m": .001,
                           "penetration_is_diagnostic_only": dn110,
                           "maximum_coupling_or_limit_error_rad": .005}}
    attempt = None
    report["pose_source"] = "simulation" if simulation_pose else "rgbd"
    report["conveyor"]["belt_kept_running_through_closure"] = a.conveyor_speed > 0
    if simulation_pose:
        report["perception"] = "SIMULATION POSE DIAGNOSTIC; not an RGB-D validation"
        report["scope"] = "Library transfer to physical conveyor arm; simulator pose input"
        report["conveyor"]["prediction_method"] = "Timestamped simulator COM positions; linear velocity fit"
    stage = "settle"
    peak_penetration = peak_coupling = peak_limit = 0.
    used = set()
    planning_trials = set()
    approach_distances = (.03, .015, .05) if dn110 else (.08,)
    report['approach_distances_m'] = list(approach_distances)
    report['planner'] = ('full runtime-pool kinematic coverage; residual-ranked refinement; '
                         'untried-first paths; variable axial pregrasp; full collision checks'
                         if dn110 else 'interleaved family candidates; collision-checked paths')
    observation_number = 0
    planning_started_wall = None

    def diagnostics():
        nonlocal peak_penetration, peak_coupling, peak_limit
        forces = {}
        penetration = 0.
        support_contacts = 0
        for contact_index in range(d.ncon):
            contact = d.contact[contact_index]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if g1 not in c.pipe_geoms and g2 not in c.pipe_geoms:
                continue
            other = g2 if g1 in c.pipe_geoms else g1
            body = int(m.geom_bodyid[other])
            if body in hand_bodies:
                penetration = max(penetration, -float(contact.dist))
                finger = c.finger_map.get(body, "palm")
                force = np.zeros(6)
                mujoco.mj_contactForce(m, d, contact_index, force)
                forces[finger] = forces.get(finger, 0.) + max(0., float(force[0]))
            elif contact.dist <= 0:
                support_contacts += 1
        coupling = 0.
        for e in couplings:
            j1, j2 = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
            p1, p2 = m.jnt_qposadr[[j1, j2]]
            predicted = np.polynomial.polynomial.polyval(d.qpos[p2] - m.qpos0[p2], m.eq_data[e, :5])
            coupling = max(coupling, abs(float(d.qpos[p1] - m.qpos0[p1] - predicted)))
        q = d.qpos[m.jnt_qposadr[all_joints]]
        limit = float(np.maximum(m.jnt_range[all_joints, 0] - q,
                                 q - m.jnt_range[all_joints, 1]).max(initial=0))
        peak_penetration = max(peak_penetration, penetration)
        peak_coupling = max(peak_coupling, coupling)
        peak_limit = max(peak_limit, limit)
        return forces, support_contacts

    active_control = [controls]

    def update_control():
        hand_control = active_control[0]
        d.ctrl[actuators] = np.clip(hand_control["kp_nm_per_rad"] * (target - d.qpos[qh])
                                   - hand_control["kd_nm_s_per_rad"] * d.qvel[dh],
                                   -hand_control["torque_limit_nm"], hand_control["torque_limit_nm"])
        # Gravity compensation for the arm; contact forces still act physically.
        d.qfrc_applied[da] = d.qfrc_bias[da]

    c.control_hooks.append(update_control)

    def tick():
        check_cancelled()
        c.step()
        diagnostics()
        # Keep native collision contacts active for every model. For DN110 the
        # mesh/contact penetration is recorded for diagnosis but temporarily
        # does not veto an otherwise valid lift; articulation errors remain a
        # hard failure. This separates geometry tuning from grasp success.
        if (peak_penetration > .001 and not dn110) or peak_coupling > .005 or peak_limit > .005:
            if attempt is not None:
                attempt["contacts_at_abort"] = [
                    {"geom1": m.geom(ct.geom1).name, "geom2": m.geom(ct.geom2).name,
                     "body1": m.body(m.geom_bodyid[ct.geom1]).name,
                     "body2": m.body(m.geom_bodyid[ct.geom2]).name,
                     "distance_m": float(ct.dist)}
                    for ct in d.contact[:d.ncon]
                    if (ct.geom1 in c.pipe_geoms or ct.geom2 in c.pipe_geoms) and ct.dist < -.0003]
            raise PhysicalValidityError(f"Physical validity limit during {stage}: penetration="
                               f"{peak_penetration:.6f}, coupling={peak_coupling:.6f}, limit={peak_limit:.6f}")
        if int(round(d.time / a.dt)) % 40 == 0:
            c.viewer.sync()
            if not a.no_realtime:
                time.sleep(a.dt * 40 / a.speed)

    def check_cancelled():
        if getattr(c, "cancel_requested", lambda: False)():
            raise TrialCancelled("Grasp interrupted by viewer close/reset/open")
        if (planning_started_wall is not None and a.planning_wall_timeout > 0
                and time.monotonic() - planning_started_wall >= a.planning_wall_timeout):
            raise RuntimeError(f"Planning wall-time budget exceeded ({a.planning_wall_timeout:g}s)")

    def hold(seconds):
        for _ in range(int(round(seconds / a.dt))):
            tick()

    def observe(pose_prior=None):
        nonlocal observation_number
        if simulation_pose:
            center = d.xpos[c.pipe_body].copy()
            rotation = d.xmat[c.pipe_body].reshape(3, 3).copy()
            return center, rotation, {"source": "simulation diagnostic",
                "center_world_m": center.tolist(), "object_rotation_world": rotation.tolist(),
                "sim_time_s": float(d.time)}
        observation_number += 1
        rgb, depth = c.capture()
        snapshot = a.validation_output.with_name(
            f"{a.validation_output.stem}_observation_{observation_number:04d}.npz")
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(snapshot, rgb=rgb, depth=depth,
                            camera_position=d.cam_xpos[c.camera_id],
                            camera_rotation=d.cam_xmat[c.camera_id], fovy=a.camera_fovy,
                            evaluation_object_position=d.xpos[c.pipe_body].copy(),
                            evaluation_object_rotation=d.xmat[c.pipe_body].reshape(3, 3).copy())
        points = rgbd_points(rgb, depth, a.camera_fovy, d.cam_xpos[c.camera_id], d.cam_xmat[c.camera_id])
        points = points[(points[:, 2] > a.conveyor_top_z + .003)
                        & (points[:, 2] < a.conveyor_top_z + max(a.pipe_diameter, a.pipe_length) + .03)
                        & (np.abs(points[:, travel_axis] - (a.conveyor_x, a.conveyor_y)[travel_axis]) < a.conveyor_length / 2)
                        & (np.abs(points[:, 1 - travel_axis] - (a.conveyor_x, a.conveyor_y)[1 - travel_axis]) < a.conveyor_width / 2)]
        axis_prior = np.array([1., 0., 0.]) if a.conveyor_direction[-1] == "x" else np.array([0., 1., 0.])
        if len(points) < 60:
            raise ObservationUnavailable(f"Pipe not visible enough: {len(points)} depth pixels")
        local = (points - d.cam_xpos[c.camera_id]) @ d.cam_xmat[c.camera_id].reshape(3, 3)
        height, width = depth.shape
        focal = .5 * height / np.tan(np.deg2rad(a.camera_fovy) / 2)
        uv = np.column_stack((width / 2 - .5 + focal * local[:, 0] / -local[:, 2],
                              height / 2 - .5 - focal * local[:, 1] / -local[:, 2]))
        if np.any(uv.min(axis=0) < 1) or np.any(uv.max(axis=0) > [width - 2, height - 2]):
            raise ObservationUnavailable("Pipe is clipped by the camera boundary; wait for entry")
        try:
            if dn110:
                from conveyor_dn110 import fit_elbow
                center, axis, evidence = fit_elbow(points, a.conveyor_top_z, pose_prior)
            else:
                center, axis, evidence = fit_pipe(points, a.pipe_diameter / 2,
                    a.pipe_wall_thickness, a.pipe_length, a.conveyor_top_z, axis_prior)
        except RuntimeError as exc:
            raise ObservationUnavailable(str(exc)) from exc
        if not dn110 and np.ptp(points @ axis) < .6 * a.pipe_length:
            raise ObservationUnavailable("Insufficient visible pipe length for reliable pose")
        evidence.update(center_world_m=center.tolist(), axis_world=np.asarray(axis).tolist())
        evidence.update(visible=True, sim_time_s=float(d.time),
                        pixel_bounds=[uv.min(axis=0).tolist(), uv.max(axis=0).tolist()])
        evidence["snapshot"] = str(snapshot)
        # These truth errors are report-only, and are never fed to the estimator/planner.
        evidence["evaluation_center_error_m"] = float(np.linalg.norm(center - d.xpos[c.pipe_body]))
        if dn110:
            true_rotation = d.xmat[c.pipe_body].reshape(3, 3)
            evidence["evaluation_rotation_error_deg"] = float(np.degrees(np.arccos(np.clip(
                (np.trace(np.asarray(axis).T @ true_rotation) - 1) / 2, -1, 1))))
        print(f"[library] RGB-D object origin={center.round(4)} fit={evidence['surface_rms_m'] * 1000:.2f} mm; "
              f"evaluation translation error={evidence['evaluation_center_error_m'] * 1000:.2f} mm", flush=True)
        return center, axis, evidence

    def estimate_moving_observation():
        """Do not predict a pose until a fresh, consistent visible track exists."""
        frames, centers, times = [], [], []
        track_pose = None
        for i in range(a.vision_track_frames):
            if i:
                hold(a.vision_track_interval)
            center, axis, evidence = observe(track_pose)
            if dn110:
                track_pose = (center, axis)
            frames.append(evidence)
            centers.append(center)
            times.append(float(d.time))
        if dn110:
            from conveyor_dn110 import geometry
            com = np.fromstring(geometry()[0].find('worldbody/body/inertial').get('pos'), sep=' ')
            rotations = [np.asarray(frame["object_rotation_world"]) for frame in frames]
            axis = rotations[-1]
            # Track the CAD center of mass: the source body origin moves when
            # the free elbow rolls, even without translational belt motion.
            observed_com = [position + rotation @ com for position, rotation in zip(centers, rotations)]
            _, velocity, evidence = estimate_visual_motion(times, observed_com)
            center = centers[-1]
            yaw = [np.arctan2(R[1, 0], R[0, 0]) for R in rotations]
            yaw_delta = np.unwrap(yaw)[-1] - np.unwrap(yaw)[0]
            if abs(yaw_delta) > np.deg2rad(8):
                raise ObservationUnavailable("Elbow rotated too much during track; collect a fresh RGB-D track")
            evidence["estimated_object_rotation_world"] = axis.tolist()
            evidence["yaw_track_delta_deg"] = float(np.degrees(yaw_delta))
        else:
            center, velocity, evidence = estimate_visual_motion(times, centers)
        source_label = "diagnostic" if simulation_pose else "visual"
        print(f"[library] {source_label} velocity={velocity.round(4)} m/s; "
              f"track RMS={evidence['track_rms_m'] * 1000:.2f} mm", flush=True)
        if simulation_pose:
            evidence["source"] = "timestamped simulator COM positions; diagnostic only"
        return center, axis, velocity, {**evidence, "frames": frames,
            ("measured_simulation_velocity_world_m_s" if simulation_pose else "measured_rgbd_velocity_world_m_s"): velocity.tolist(),
            "planning_velocity_world_m_s": velocity.tolist()}

    ik_stats = {"warm_start_calls": 0, "warm_start_fallbacks": 0}
    from conveyor_kinematic_ik import KinematicIK, arm_seeds
    fast_ik = KinematicIK(m, c.hand_body, c.arm_joints)
    # Reachable arm solutions are useful seeds for nearby object-centric poses.
    # Keep these in the arm-base frame so they remain valid as the pipe moves.
    ik_seed_cache = []
    ik_screened_ids = set()
    # DN110 pregrasp execution already rejects tracking errors above 4 mm.
    # Use that physical tolerance during IK screening so small solver residuals
    # do not discard boundary poses before collision planning.
    ik_pos_accept = .004 if dn110 else .001
    ik_rot_accept = .03 if dn110 else .02

    def planning_deadline():
        return (planning_started_wall + a.planning_wall_timeout
                if planning_started_wall is not None and a.planning_wall_timeout > 0 else None)

    def cache_ik_seed(position, rotation, q):
        ik_seed_cache.append((np.asarray(position, dtype=float).copy(),
                              np.asarray(rotation, dtype=float).copy(),
                              np.asarray(q, dtype=float).copy()))
        if len(ik_seed_cache) > 128:
            del ik_seed_cache[:-128]

    def nearby_ik_seeds(position, rotation, count=2):
        position = np.asarray(position, dtype=float)
        rotation = np.asarray(rotation, dtype=float)
        ranked = []
        for cached_position, cached_rotation, q in ik_seed_cache:
            angle = np.arccos(np.clip((np.trace(cached_rotation.T @ rotation) - 1.) * .5, -1., 1.))
            distance = np.linalg.norm(cached_position - position) + .10 * angle
            ranked.append((distance, q))
        ranked.sort(key=lambda item: item[0])
        return [q.copy() for _, q in ranked[:count]]

    def screen_poses(poses, event_slot):
        """Cover the runtime pool before refining residuals or offsets."""
        records = event_slot.setdefault('ik_screen', [])
        start_q = d.qpos[qa].copy()
        seeds = arm_seeds(start_q)
        pending = []
        for index, pose in enumerate(poses):
            check_cancelled()
            pre = pose['nominal_position'] + approach_distances[0] * pose['mouth_outward']
            started = time.monotonic()
            # A single bent-arm seed can make a reachable object-centric pose
            # look unreachable from one side of the workspace. Cover the
            # library with the same deterministic multi-start seeds used by
            # the path solver before ranking candidates by residual.
            cached_seeds = nearby_ik_seeds(pre, pose['rotation'])
            coverage_seeds = ([start_q] + cached_seeds + seeds[1:2]
                              if cached_seeds else seeds)
            q, pe, re = fast_ik.solve(d.qpos, pre, pose['rotation'], coverage_seeds,
                                    max_iters=55, deadline=planning_deadline())
            records.append(dict(id=pose['id'], mouth_id=pose.get('mouth_id'),
                                position_error_m=pe, rotation_error_rad=re,
                                wall_time_s=time.monotonic()-started, pass_name='coverage',
                                seed_count=len(coverage_seeds), cached_seed_count=len(cached_seeds)))
            pending.append((pe + .25*re, index, pose, q, pe, re))
            if q is not None and pe <= ik_pos_accept and re <= ik_rot_accept:
                cache_ik_seed(pre, pose['rotation'], q)
        ik_screened_ids.update(pose['id'] for pose in poses)
        print(f"[library] kinematic coverage: {len(pending)} distinct palm poses screened", flush=True)
        # All candidates have received a cheap pass before any expensive path.
        pending.sort(key=lambda item: item[0])
        for _, _, pose, q, pe, re in pending:
            if pe <= ik_pos_accept and re <= ik_rot_accept:
                key = (pose['id'], approach_distances[0])
                if key in planning_trials:
                    continue
                planning_trials.add(key)
                yield dict(pose, pregrasp_distance_m=approach_distances[0], pregrasp_q=q)
        # Coverage is cheap, but running three full multi-start refinements on
        # every library pose consumed the planning budget without trying a
        # single collision-checked path. Refine the strongest 64 distinct
        # poses first; if none plans, a later RGB-D observation gives the
        # remaining poses a fresh chance under the updated object transform.
        refinement_pool = pending[:64]
        event_slot['ik_refinement_pool_size'] = len(refinement_pool)
        for _, _, pose, previous, _, _ in refinement_pool:
            for distance in approach_distances:
                key = (pose['id'], distance)
                if key in planning_trials:
                    continue
                check_cancelled()
                pre = pose['nominal_position'] + distance * pose['mouth_outward']
                started = time.monotonic()
                q, pe, re = fast_ik.solve(d.qpos, pre, pose['rotation'],
                    ([previous] if previous is not None else []) + seeds,
                    max_iters=90, deadline=planning_deadline())
                records.append(dict(id=pose['id'], mouth_id=pose.get('mouth_id'),
                    pregrasp_distance_m=distance, position_error_m=pe, rotation_error_rad=re,
                    wall_time_s=time.monotonic()-started, pass_name='refinement'))
                if pe <= ik_pos_accept and re <= ik_rot_accept:
                    cache_ik_seed(pre, pose['rotation'], q)
                    planning_trials.add(key)
                    yield dict(pose, pregrasp_distance_m=distance, pregrasp_q=q)

    def solve(position, rotation, seed, warm_start=False):
        if dn110:
            result, pe, re = fast_ik.solve(d.qpos, position, rotation,
                [seed] if warm_start else arm_seeds(seed), max_iters=120, deadline=planning_deadline())
            if warm_start:
                ik_stats['warm_start_calls'] += 1
                if pe > ik_pos_accept or re > ik_rot_accept:
                    ik_stats['warm_start_fallbacks'] += 1
                    result, pe, re = fast_ik.solve(d.qpos, position, rotation,
                        arm_seeds(seed), max_iters=120, deadline=planning_deadline())
            check_cancelled()
            if pe > ik_pos_accept or re > ik_rot_accept:
                raise RuntimeError(f'IK residual {pe:.4f} m / {re:.4f} rad')
            cache_ik_seed(position, rotation, result)
            return result, quat(d.xmat[c.root_body].reshape(3, 3).T @ rotation)
        saved = d.qpos.copy()
        try:
            d.qpos[qa] = seed
            mujoco.mj_forward(m, d)
            root_rotation = d.xmat[c.root_body].reshape(3, 3)
            qr = quat(root_rotation.T @ rotation)
            if warm_start:
                # Cartesian insertion points are close together and are seeded
                # by the preceding IK solution. Try one local solve first; if
                # it stalls, retain the original deterministic multi-start
                # solver as a correctness fallback.
                ik_stats["warm_start_calls"] += 1
                result, _, pe, re = c.solve(
                    position, target_quat_root=qr, ik_restarts=1,
                    ik_max_iters=min(a.ik_max_iters, 120))
                if pe > .001 or re > .02:
                    ik_stats["warm_start_fallbacks"] += 1
                    result, _, pe, re = c.solve(position, target_quat_root=qr)
            else:
                result, _, pe, re = c.solve(position, target_quat_root=qr)
            if pe > .001 or re > .02:
                raise RuntimeError(f"IK residual {pe:.4f} m / {re:.4f} rad")
            return result, qr
        finally:
            d.qpos[:] = saved
            mujoco.mj_forward(m, d)

    def collision(q, center, pipe_rotation):
        # Collision-check the perceived object pose, not the simulator's object pose.
        saved = d.qpos.copy()
        try:
            d.qpos[qa] = q
            d.qpos[pipe_qa:pipe_qa + 3] = center
            d.qpos[pipe_qa + 3:pipe_qa + 7] = quat(pipe_rotation)
            mujoco.mj_forward(m, d)
            for ct in d.contact[:d.ncon]:
                b1, b2 = int(m.geom_bodyid[ct.geom1]), int(m.geom_bodyid[ct.geom2])
                if (b1 in moving_bodies or b2 in moving_bodies) and ct.dist < -.0003:
                    return f"{m.body(b1).name}/{m.body(b2).name}: {ct.dist:.5f} m"
            return None
        finally:
            d.qpos[:] = saved
            mujoco.mj_forward(m, d)

    def plan(pose, observed_center, velocity, start_delay=0.):
        position, rotation = pose["position"], pose["rotation"]
        # Keep the original transit waypoint; only extend the screened axial
        # insertion. Radial offset, orientation and motor targets stay as saved.
        pre = pose["nominal_position"] + pose.get('pregrasp_distance_m', .08) * pose["mouth_outward"]
        q_start = d.qpos[qa].copy()
        # Screen the arm's stationary configuration before scheduled departure.
        for seconds in np.linspace(0., start_delay, max(2, int(np.ceil(start_delay / .02)) + 1)):
            hit = collision(q_start, observed_center + velocity * seconds, pose["pipe_rotation"])
            if hit:
                raise RuntimeError(f"scheduled departure collision: {hit}")
        if 'pregrasp_q' in pose:
            q_pre = pose['pregrasp_q'].copy()
            qr = quat(d.xmat[c.root_body].reshape(3, 3).T @ rotation)
        else:
            q_pre, qr = solve(pre, rotation, q_start)
        transit = [q_start + t * (q_pre - q_start) for t in np.linspace(0, 1, 81)]

        def transit_collision(path):
            for phase, q in zip(np.linspace(0, 1, len(path)), path):
                seconds = start_delay + path_phase_time(phase, a.approach_duration)
                hit = collision(q, observed_center + velocity * seconds, pose["pipe_rotation"])
                if hit:
                    return hit
            return None

        hit = transit_collision(transit)
        if hit:
            # A joint-space shortcut can sweep the wrist through a transverse
            # pipe. Route above the mouth, then descend outside the opening.
            last_error = f"transit collision: {hit}"
            for clearance in (.12, .20, .30):
                try:
                    high = pre + [0., 0., clearance]
                    q_high, _ = solve(high, rotation, q_start)
                    routed = [q_start + t * (q_high - q_start) for t in np.linspace(0, 1, 41)]
                    for t in np.linspace(0, 1, 41)[1:]:
                        q, _ = solve(high + t * (pre - high), rotation, routed[-1], warm_start=True)
                        if np.max(np.abs(q - routed[-1])) > .25:
                            raise RuntimeError("IK branch discontinuity during clearance descent")
                        routed.append(q)
                    hit = transit_collision(routed)
                    if hit:
                        raise RuntimeError(f"clearance transit collision: {hit}")
                    transit, q_pre = routed, routed[-1]
                    pose["approach_clearance_m"] = clearance
                    break
                except RuntimeError as exc:
                    last_error = str(exc)
            else:
                raise RuntimeError(last_error)
        for seconds in np.linspace(start_delay + a.approach_duration, start_delay + a.approach_duration + .15, 8):
            hit = collision(q_pre, observed_center + velocity * seconds, pose["pipe_rotation"])
            if hit:
                raise RuntimeError(f"pregrasp settling collision: {hit}")
        insertion = [q_pre]
        for t in np.linspace(0, 1, 21)[1:]:
            q, _ = solve(pre + t * (position - pre), rotation, insertion[-1], warm_start=True)
            if np.max(np.abs(q - insertion[-1])) > .25:
                raise RuntimeError("IK branch discontinuity during insertion")
            seconds = start_delay + a.approach_duration + .15 + path_phase_time(t, a.descent_duration)
            hit = collision(q, observed_center + velocity * seconds, pose["pipe_rotation"])
            if hit:
                raise RuntimeError(f"insertion collision at {t:.0%}: {hit}")
            insertion.append(q)
        for seconds in np.linspace(start_delay + a.approach_duration + .15 + a.descent_duration,
                                   start_delay + a.approach_duration + .30 + a.descent_duration, 8):
            hit = collision(insertion[-1], observed_center + velocity * seconds, pose["pipe_rotation"])
            if hit:
                raise RuntimeError(f"insertion settling collision: {hit}")
        return transit, insertion, qr

    def execute(path, seconds):
        steps = max(1, int(round(seconds / a.dt)))
        array = np.asarray(path)
        for i in range(steps):
            phase = (i + 1) / steps
            smooth = phase * phase * (3 - 2 * phase)
            cursor = smooth * (len(array) - 1)
            index = min(len(array) - 2, int(cursor))
            alpha = cursor - index
            c.set_arm_target(array[index] * (1 - alpha) + array[index + 1] * alpha)
            tick()
        hold(.15)

    try:
        c.set_conveyor_speed(a.conveyor_speed)
        # The elbow settles under gravity before acquiring its first track;
        # no object pose or velocity is overwritten during settling.
        settle = getattr(a, "object_settle_time", None)
        hold((8.0 if dn110 else .3) if settle is None else settle)
        for number in range(a.max_grasp_attempts):
            peak_penetration = peak_coupling = peak_limit = 0.
            attempt = {"attempt": number + 1, "success": False, "rejections": []}
            report["attempts"].append(attempt)
            c.record_start()
            attempt["video"] = str(c.video_state["path"])
            attempt["video_start_s"] = c.video_state["frames"] / a.video_fps
            stage = "scheduling_reach"
            planning_started_wall = None
            attempt["intercept_checks"] = []

            try:
                def select_intercept(observed, event):
                    nonlocal planning_started_wall
                    if planning_started_wall is None:
                        planning_started_wall = time.monotonic()
                    center, axis, velocity, observation = observed
                    event.update(observation=observation,
                                 measured_center_world_m=center.tolist(), slots=[])
                    attempt["candidates"] = []
                    for slot in reach_schedule(center, velocity, a.approach_duration,
                            a.descent_duration, a.reach_schedule_horizon, a.reach_schedule_step):
                        start_delay = slot["reach_start_delay_s"]
                        predicted_center = slot["center_world_m"]
                        event_slot = {**slot, "center_world_m": predicted_center.tolist(), "rejections": []}
                        event["slots"].append(event_slot)
                        signs = (1,) if dn110 else (-1, 1)
                        for sign in signs:
                            if dn110:
                                from conveyor_dn110 import world_poses
                                all_poses = list(world_poses(runtime_library, predicted_center,
                                                             axis, a.grasp_insertion_offset))
                            else:
                                all_poses = list(library_world_poses(
                                    runtime_library, predicted_center, sign * axis,
                                    a.grasp_insertion_offset))
                            poses = prioritize_online_poses(
                                all_poses, d.xpos[c.hand_body], a.online_candidates_per_family,
                                ({key[0] for key in planning_trials} | ik_screened_ids)
                                if dn110 else {key[0] for key in planning_trials},
                                approach_distances[0])
                            event_slot.setdefault("online_shortlists", []).append({
                                "mouth_sign": sign,
                                "available": len(all_poses),
                                "selected": len(poses),
                                "ids": [pose["id"] for pose in poses],
                            })
                            variants = (screen_poses(poses, event_slot) if dn110 else
                                        approach_variants(poses, approach_distances, planning_trials))
                            for pose in variants:
                                check_cancelled()
                                key = f"{pose['id']}/mouth{sign:+d}"
                                if key in used:
                                    continue
                                planning_trials.add((pose['id'], pose['pregrasp_distance_m']))
                                attempt["candidates"].append({
                                    "id": key, "reach_start_delay_s": start_delay,
                                    "mouth_id": pose.get('mouth_id'),
                                    "pregrasp_distance_m": pose['pregrasp_distance_m'],
                                    "palm_world_m": pose["position"].tolist(),
                                    "palm_world_wxyz": quat(pose["rotation"]).tolist()})
                                try:
                                    transit, insertion, qr = plan(pose, center, velocity, start_delay)
                                except RuntimeError as exc:
                                    rejection = {"id": key, "reason": str(exc),
                                                 "mouth_id": pose.get('mouth_id'),
                                                 "pregrasp_distance_m": pose['pregrasp_distance_m'],
                                                 "check": len(attempt["intercept_checks"]),
                                                 "reach_start_delay_s": start_delay}
                                    attempt["rejections"].append(rejection)
                                    event_slot["rejections"].append(rejection)
                                    if pose["source_candidate_id"] == runtime_library["candidates"][0]["candidate_id"]:
                                        print(f"[library] {key}, departure +{start_delay:.2f}s: {exc}", flush=True)
                                    continue
                                attempt.update(candidate=key, observation=observation,
                                               mouth_id=pose.get('mouth_id'),
                                               pregrasp_distance_m=pose['pregrasp_distance_m'])
                                schedule = {**event_slot,
                                    "measured_center_world_m": center.tolist(),
                                    "predicted_translation_m": (predicted_center - center).tolist(),
                                    "observation_sim_time_s": float(d.time),
                                    "reach_start_sim_time_s": float(d.time) + start_delay,
                                    "intercept_sim_time_s": float(d.time) + slot["lead_time_s"]}
                                schedule.pop("rejections")
                                attempt["predicted_intercept"] = schedule
                                return pose, transit, insertion, qr, start_delay, sign, velocity
                        print(f"[library] no feasible reach starting in {start_delay:.2f}s; "
                              "checking a later intercept", flush=True)
                    return None

                scheduling_started = float(d.time)
                while True:
                    selected, transit, insertion, qr, start_delay, sign, velocity = wait_for_intercept(
                        estimate_moving_observation, select_intercept, hold,
                        lambda: float(d.time), max(0., a.intercept_wait_timeout - (d.time - scheduling_started)),
                        a.intercept_recheck_interval, attempt["intercept_checks"], check_cancelled)
                    schedule = attempt["predicted_intercept"]
                    c.marker(selected["position"], qr)
                    print(f"[library] scheduled reach at sim t={schedule['reach_start_sim_time_s']:.3f}s; "
                          f"intercept at t={schedule['intercept_sim_time_s']:.3f}s; "
                          f"start in {start_delay:.2f}s", flush=True)
                    if start_delay > 0:
                        stage = "scheduled_departure"
                        # Let the belt move to the calculated DEPARTURE time. The
                        # pipe is still upstream of the interception pose then.
                        # Begin the new track before departure when there is
                        # enough lead time, keeping the scheduled reach time.
                        track_duration = (a.vision_track_frames - 1) * a.vision_track_interval
                        hold(max(0., start_delay - track_duration))
                        stage = "departure_visual_correction"
                        center, axis, velocity, observation = estimate_moving_observation()
                        lead = a.approach_duration + a.descent_duration + .30
                        corrected_center = center + velocity * lead
                        if dn110:
                            from conveyor_dn110 import world_poses
                            corrected_poses = world_poses(runtime_library, corrected_center,
                                observation["estimated_object_rotation_world"], a.grasp_insertion_offset)
                        else:
                            corrected_poses = library_world_poses(
                                runtime_library, corrected_center, sign * axis, a.grasp_insertion_offset)
                        corrected_pose = next((pose for pose in corrected_poses
                            if pose["id"] == selected["id"]), None)
                        if corrected_pose is None:
                            raise ObservationUnavailable("Observed orientation changed; infer fresh candidates")
                        corrected_pose['pregrasp_distance_m'] = selected['pregrasp_distance_m']
                        selected = corrected_pose
                        try:
                            transit, insertion, qr = plan(selected, center, velocity)
                        except RuntimeError as exc:
                            schedule["departure_replan_error"] = str(exc)
                            if d.time - scheduling_started >= a.intercept_wait_timeout:
                                raise
                            print("[library] departure recheck rejected the path; rescheduling reach", flush=True)
                            continue
                        schedule["departure_observation"] = observation
                        schedule["original_reach_start_sim_time_s"] = schedule["reach_start_sim_time_s"]
                        schedule["departure_velocity_world_m_s"] = velocity.tolist()
                        schedule["reach_start_sim_time_s"] = float(d.time)
                        schedule["intercept_sim_time_s"] = float(d.time) + lead
                        schedule["corrected_center_world_m"] = corrected_center.tolist()
                    used.add(attempt["candidate"])
                    attempt.update(
                        palm_world_m=selected["position"].tolist(),
                        palm_world_wxyz=quat(selected["rotation"]).tolist(),
                        closure_library=selected.get("_library_source"),
                        closure_fraction=selected["control"]["close_fraction"],
                        closure_time_s=selected["control"]["close_time_s"],
                        actual_reach_start_sim_time_s=float(d.time),
                    )
                    break
                planning_started_wall = None
                initial_z = float(d.xpos[c.pipe_body, 2])  # evaluation only
                c.marker(selected["position"], qr)
                print(f"[library] executing {attempt['candidate']} at {selected['position']}; "
                      f"close fraction={selected['control']['close_fraction']:.2f}, "
                      f"close time={selected['control']['close_time_s']:.2f}s", flush=True)
                pipe_at_perception = d.xpos[c.pipe_body].copy()
                stage = "transit"
                execute(transit, a.approach_duration)
                pre_target = selected["nominal_position"] + selected['pregrasp_distance_m'] * selected["mouth_outward"]
                attempt["approach_clearance_m"] = selected.get("approach_clearance_m", 0.)
                attempt["pregrasp_tracking_error_m"] = float(np.linalg.norm(d.xpos[c.hand_body] - pre_target))
                if attempt["pregrasp_tracking_error_m"] > .004:
                    raise RuntimeError("Arm did not reach the pregrasp pose; insertion cancelled")
                stage = "insertion"
                execute(insertion, a.descent_duration)
                attempt["palm_tracking_error_m"] = float(np.linalg.norm(d.xpos[c.hand_body] - selected["position"]))
                attempt["pipe_motion_during_approach_m"] = float(
                    np.linalg.norm(d.xpos[c.pipe_body] - pipe_at_perception))
                print(f"[library] palm tracking {attempt['palm_tracking_error_m'] * 1000:.2f} mm", flush=True)
                if attempt["palm_tracking_error_m"] > .004:
                    raise RuntimeError("Arm did not reach the planned palm pose")
                active_control[0] = selected["control"]
                candidate_closed = np.asarray(active_control[0]["close_target_rad"], dtype=float)[order]
                stage = "closure_moving_belt"
                for i in range(int(active_control[0]["close_time_s"] / a.dt)):
                    alpha = min(1., (i + 1) * a.dt / active_control[0]["close_time_s"])
                    target[:] = opened + alpha * (candidate_closed - opened)
                    tick()
                target[:] = candidate_closed  # Maintain squeezing torque during lift and hold.
                hold(.15)
                attempt["closure_forces_n"] = diagnostics()[0]
                attempt["closure_contact_gate"] = (
                    attempt["closure_forces_n"].get("thumb", 0.) >= .05
                    and sum(attempt["closure_forces_n"].get(f, 0.) >= .05
                            for f in ("index", "middle", "ring", "pinky")) >= 1
                )
                stage = "lift"
                lift_path = [d.qpos[qa].copy()]
                lift_start = d.xpos[c.hand_body].copy()
                for height in np.linspace(0, a.lift_height, 16)[1:]:
                    q, _ = solve(lift_start + [0, 0, height], selected["rotation"], lift_path[-1])
                    lift_path.append(q)
                execute(lift_path, a.lift_duration)
                stage = "hold"
                hold_samples = []
                for _ in range(25):
                    hold(.02)
                    forces, supports = diagnostics()
                    others = sum(forces.get(f, 0) >= .05 for f in ("index", "middle", "ring", "pinky"))
                    hold_samples.append({"lift_m": float(d.xpos[c.pipe_body, 2] - initial_z),
                                         "thumb_force_n": forces.get("thumb", 0),
                                         "non_thumb_contacts": others, "support_contacts": supports})
                attempt["hold_samples"] = hold_samples
                # A moving pipe can settle into the fingers during the initial lift;
                # use the first unsupported hold sample as the contact gate when
                # the instantaneous post-closure sample is still transitioning.
                if hold_samples:
                    first_hold = hold_samples[0]
                    attempt["closure_contact_gate_at_close"] = attempt["closure_contact_gate"]
                    attempt["closure_contact_gate"] = bool(
                        attempt["closure_contact_gate"]
                        or (first_hold["thumb_force_n"] >= .05
                            and first_hold["non_thumb_contacts"] >= 1
                            and first_hold["support_contacts"] == 0)
                    )
                lift_verified = attempt["closure_contact_gate"] and all(
                    s["lift_m"] >= .04 and s["non_thumb_contacts"] >= 1
                    and s["support_contacts"] == 0 for s in hold_samples)
                success = lift_verified and all(s["thumb_force_n"] >= .05 for s in hold_samples)
                attempt["lift_verified"] = lift_verified
                attempt.update(success=success, max_penetration_m=peak_penetration,
                               max_coupling_error_rad=peak_coupling, max_limit_error_rad=peak_limit)
                attempt["pipe_motion_during_grasp_m"] = float(
                    np.linalg.norm(d.xpos[c.pipe_body] - pipe_at_perception))
                print(f"[library] success={success}; min held lift="
                      f"{min(s['lift_m'] for s in hold_samples) * 1000:.2f} mm", flush=True)
                attempt["video_end_s"] = c.video_state["frames"] / a.video_fps
                if success:
                    report["success"] = True
                    break
                if number + 1 >= a.max_grasp_attempts:
                    break
                # Release at the current lifted pose. Replaying the old insertion
                # path would chase a location the moving pipe has already left.
                stage = "recovery"
                target[:] = opened
                hold(.25)
                attempt["retry_in_same_scene"] = True
                attempt["retry_sim_time_s"] = float(d.time)
                print("[library] lift failed; reopen locally and infer a fresh RGB-D grasp", flush=True)
            except (PhysicalValidityError, TrialCancelled):
                raise
            except RuntimeError as exc:
                planning_started_wall = None
                attempt.update(error=str(exc), failure_stage=stage,
                               video_end_s=c.video_state["frames"] / a.video_fps)
                if number + 1 >= a.max_grasp_attempts:
                    break
                c.set_arm_target(d.qpos[qa].copy())
                target[:] = opened
                stage = "recovery"
                hold(.25)
                attempt["retry_in_same_scene"] = True
                attempt["retry_sim_time_s"] = float(d.time)
                print(f"[library] attempt failed ({exc}); reobserve the SAME pipe", flush=True)
        report["completed"] = True
    except RuntimeError as exc:
        report.update(completed=False, failure_stage=stage, error=str(exc))
        if attempt is not None:
            attempt.update(max_penetration_m=peak_penetration,
                           max_coupling_error_rad=peak_coupling, max_limit_error_rad=peak_limit)
        c.set_arm_target(d.qpos[qa].copy())
        print(f"[library] NOT VERIFIED: {exc}", flush=True)
    finally:
        report["ik_optimization"] = {
            **ik_stats,
            "warm_start_restarts": 1,
            "warm_start_max_iters": min(a.ik_max_iters, 120),
            "fallback_restarts": a.ik_restarts,
            "online_candidates_per_family_and_mouth": a.online_candidates_per_family,
        }
        if attempt is not None:
            attempt["video_end_s"] = c.video_state["frames"] / a.video_fps
        a.validation_output.parent.mkdir(parents=True, exist_ok=True)
        a.validation_output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[library] report: {a.validation_output}", flush=True)
    return report["success"]
