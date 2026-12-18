"""Pose tracking, projection geometry and validation without camera, UI or CUDA imports."""

from dataclasses import dataclass
from inspect import signature
import json
import time

import cv2
import numpy as np


UNIT_TO_M = {"mm": 0.001, "m": 1.0}
MAX_REVIEW_ROTATION_DEG = 12.0
MAX_REVIEW_TRANSLATION_M = 0.05
LOCAL_ROTATION_OFFSETS = np.vstack((np.zeros(3), np.eye(3), -np.eye(3))) * np.deg2rad(15)
REGISTRATION_SHORTLIST_SIZE = 16


def load_cad_from_target(path):
    geometry = json.loads(path.read_text(encoding="utf-8-sig"))
    units = geometry.get("units", "mm")
    if units not in UNIT_TO_M:
        raise ValueError(f"Unsupported geometry units {units!r}: {path}")
    target_from_cad = np.asarray(geometry["cad_to_target"], dtype=float)
    if (
        target_from_cad.shape != (4, 4)
        or not np.isfinite(target_from_cad).all()
        or not np.allclose(target_from_cad[3], [0, 0, 0, 1])
    ):
        raise ValueError(f"cad_to_target must be a finite 4x4 homogeneous transform: {path}")
    rotation = target_from_cad[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4) or not np.isclose(
        np.linalg.det(rotation), 1, atol=1e-4
    ):
        raise ValueError(f"cad_to_target must contain a proper rotation: {path}")
    target_from_cad[:3, 3] *= UNIT_TO_M[units]
    return np.linalg.inv(target_from_cad)


class RejectedMask(ValueError):
    """A candidate that cannot be registered on this frame."""


@dataclass
class RegistrationInput:
    rgb: np.ndarray
    depth: np.ndarray
    K: np.ndarray
    mask: np.ndarray
    box: np.ndarray
    score: float | None


def prepare_registration(rgb, depth, K, max_width, box, mask, segment_box):
    h, w = rgb.shape[:2]
    scale = min(1.0, max_width / w)
    size = round(w * scale), max(1, round(h * scale))
    sx, sy = size[0] / w, size[1] / h
    image = cv2.resize(rgb, size, interpolation=cv2.INTER_LINEAR)
    z = cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST)
    intrinsic = K.copy()
    intrinsic[0] *= sx
    intrinsic[1] *= sy
    score = None
    if mask is None:
        mask, score = segment_box(image, box * [sx, sy, sx, sy])
    else:
        mask = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    ys, xs = np.nonzero(mask)
    if len(xs) < 128 or np.count_nonzero(z[mask] > 0) < max(128, len(xs) // 10):
        raise RejectedMask("Insufficient aligned depth in target mask")
    mask_box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
    if not box_in_view(mask_box, image.shape, margin=1):
        raise RejectedMask("Target mask clipped | Move target fully into view")
    return RegistrationInput(image, z, intrinsic, mask, mask_box, score)


class TrackingSession:
    def __init__(self, estimator, synchronize):
        self.estimator = estimator
        self.synchronize = synchronize
        self.supports_shortlist = "refine_top_k" in signature(estimator.register).parameters
        self.confirmed_pose = None
        self._confirmed_state = None
        self._register_at = 0.0

    def seek_action(self, now):
        if now >= self._register_at:
            return "register"
        return "recover" if self._confirmed_state is not None else "wait"

    def begin_registration(self, now):
        # Throttle even if segmentation/depth checks reject the candidate.
        self._register_at = now + 5.0

    def allow_registration_retry(self):
        self._register_at = 0.0

    def register(self, rgb, depth, K, mask, iterations, *, shortlist_size=None):
        self.estimator.pose_last = None
        options = {"refine_top_k": shortlist_size} if shortlist_size is not None else {}
        pose = self.estimator.register(
            K=K, rgb=rgb, depth=depth, ob_mask=mask, iteration=iterations, **options
        )
        self.synchronize()
        return pose

    def track(self, rgb, depth, K, *, recover=False, timings_ms=None):
        if recover:
            self.estimator.pose_last = self._confirmed_state.clone()
        pose = self.estimator.track_one(rgb=rgb, depth=depth, K=K, iteration=4 if recover else 2)
        self.synchronize()
        if timings_ms is not None:
            refiner = self.estimator.refiner
            for name, events in refiner.profile_events.items():
                key = f"recovery_{name}" if recover else name
                timings_ms[key] = sum(start.elapsed_time(end) for start, end in events)
            key = "recovery_empty_cache" if recover else "empty_cache"
            timings_ms[key] = refiner.profile_cache_ms
        return pose

    def relocalize(self, candidate, validate):
        center = self.estimator.guess_translation(candidate.depth, candidate.mask, candidate.K)
        if not np.isfinite(center).all() or center[2] <= 0:
            return None
        seed = self._confirmed_state.reshape(4, 4).clone()
        seed[:3, 3] = seed.new_tensor(center)
        state_to_keep = self.estimator.pose_last
        try:
            for offset in LOCAL_ROTATION_OFFSETS:
                hypothesis = seed.clone()
                rotation, _ = cv2.Rodrigues(offset)
                hypothesis[:3, :3] = seed.new_tensor(rotation) @ seed[:3, :3]
                self.estimator.pose_last = hypothesis
                pose = self.track(candidate.rgb, candidate.depth, candidate.K)
                validation = validate(
                    pose, candidate.box, candidate.depth, evaluation_K=candidate.K
                )
                if validation["accepted"]:
                    state_to_keep = self.estimator.pose_last
                    return pose, validation
        finally:
            self.estimator.pose_last = state_to_keep
        return None

    def confirm(self, pose):
        self.confirmed_pose = pose.copy()
        self._confirmed_state = self.estimator.pose_last.clone()

    def reset_after_stream_gap(self):
        self.estimator.pose_last = None
        self.confirmed_pose = None
        self._confirmed_state = None
        self._register_at = 0.0

    def tracking_lost(self, now):
        self.estimator.pose_last = None
        self._register_at = now + 3.0


class PosePipeline:
    """Shared register/track/recover policy. Frontends inject I/O via the ui object.

    ui attributes: read_frame(), present(bgr, status)->bool, emit(dict), log(str),
    draw(bgr, cad_pose, target_pose)->image, interactive (bool), closed()->bool.
    """

    def __init__(
        self,
        session,
        detector,
        segment_box,
        corners,
        K,
        validate,
        *,
        init_width,
        est_refine_iter,
        check_period_s=0.25,
        target_name="dn110mm-U031",
        show_yolo_box=False,
        detector_grace_s=1.2,
    ):
        self.session = session
        self.detector = detector
        self.segment_box = segment_box
        self.corners = corners
        self.K = K
        self.validate = validate
        self.init_width = init_width
        self.est_refine_iter = est_refine_iter
        self.check_period_s = check_period_s
        self.target_name = target_name
        self.show_yolo_box = show_yolo_box
        self.detector_grace_s = detector_grace_s
        self.check_period_s = check_period_s

    def draw_detection(self, bgr, detection):
        if self.show_yolo_box and detection is not None:
            box, confidence, _ = detection
            x0, y0, x1, y1 = np.rint(box).astype(int)
            color = (0, 200, 255)
            cv2.rectangle(bgr, (x0, y0), (x1, y1), color, 2)
            cv2.putText(
                bgr,
                f"{self.target_name} {confidence:.0%}",
                (x0, max(14, y0 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
        return bgr

    def seek(self, ui):
        deadline = float("inf") if ui.interactive else time.monotonic() + 25
        status = "Aim at the target"
        try_local = self.session.confirmed_pose is not None
        retry_full = False
        redetected = None

        def redetection_timing():
            if redetected is None:
                return {}
            frame, detected_at = redetected
            return {
                "redetected_frame": frame,
                "redetect_to_valid_ms": (time.perf_counter() - detected_at) * 1000,
            }

        while time.monotonic() < deadline:
            started = time.perf_counter()
            if ui.closed():
                print(json.dumps({"event": "ui_closed", "stage": "seek"}), flush=True)
                return None
            rgb, depth, number, timestamp = ui.read_frame()
            if ui.closed():
                print(json.dumps({"event": "ui_closed", "stage": "seek_after_read"}), flush=True)
                return None
            if getattr(ui, "consume_stream_gap", lambda: False)():
                self.session.reset_after_stream_gap()
                try_local = False
                retry_full = False
                redetected = None
                ui.emit({"event": "tracking_reset_after_camera_gap"})
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if hasattr(self.detector, "set_reference_box"):
                reference = None
                if (
                    self.session.confirmed_pose is not None
                    and self.session.seek_action(time.monotonic()) == "recover"
                ):
                    reference = projected_box(self.K, self.corners, self.session.confirmed_pose)
                self.detector.set_reference_box(reference)
            detection = self.detector.predict(bgr)
            if detection is None or not box_in_view(detection[0], bgr.shape):
                status = (
                    "Aim at the target"
                    if detection is None
                    else "Target clipped | Move it fully into view"
                )
                if not ui.present(
                    self.draw_detection(bgr, detection), f"{status} | Q or Esc to quit"
                ):
                    return None
                continue
            box, confidence, mask = detection
            if redetected is None and self.session.confirmed_pose is not None:
                redetected = number, time.perf_counter()
            action = self.session.seek_action(time.monotonic())
            if action == "recover" or try_local:
                recovered = self.session.track(rgb, depth, self.K, recover=True)
                validation = self.validate(recovered, box, depth)
                elapsed = (time.perf_counter() - started) * 1000
                if validation["accepted"]:
                    ui.emit(
                        {
                            "event": "tracking_recovered",
                            "frame": number,
                            "validation": validation,
                            "backend": "last_confirmed_pose",
                            **redetection_timing(),
                        }
                    )
                    return recovered, bgr, number, timestamp, elapsed, validation, "recover"
            if action != "register" and not try_local:
                status = (
                    "Recovering from last confirmed pose"
                    if action == "recover"
                    else "Waiting before registration retry"
                )
                if not ui.present(self.draw_detection(bgr, detection), status):
                    return None
                continue
            if action == "register":
                self.session.begin_registration(time.monotonic())
            attempt_local = try_local
            try_local = False
            try:
                candidate = prepare_registration(
                    rgb, depth, self.K, self.init_width, box, mask, self.segment_box
                )
            except RejectedMask as exc:
                status = str(exc)
                if not ui.present(self.draw_detection(bgr, detection), status):
                    return None
                continue
            if attempt_local:
                local_started = time.perf_counter()
                match = self.session.relocalize(candidate, self.validate)
                local_ms = (time.perf_counter() - local_started) * 1000
                if match is not None:
                    pose, validation = match
                    elapsed = (time.perf_counter() - started) * 1000
                    ui.emit(
                        {
                            "event": "tracking_recovered",
                            "frame": number,
                            "validation": validation,
                            "backend": "local_relocalization",
                            "local_relocalization_ms": local_ms,
                            **redetection_timing(),
                        }
                    )
                    return pose, bgr, number, timestamp, elapsed, validation, "recover"
                ui.emit(
                    {
                        "event": "local_relocalization_rejected",
                        "frame": number,
                        "local_relocalization_ms": local_ms,
                    }
                )
                if action == "recover":
                    status = "Recovering from last confirmed pose"
                    if not ui.present(self.draw_detection(bgr, detection), status):
                        return None
                    continue
            mask_info = {"mask_backend": "sam2"}
            if candidate.score is not None:
                mask_info["sam2_score"] = candidate.score
            if ui.interactive:
                overlay = bgr.copy()
                overlay_mask = cv2.resize(
                    candidate.mask.astype(np.uint8),
                    (rgb.shape[1], rgb.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
                overlay[overlay_mask] = (
                    overlay[overlay_mask] * 0.55 + np.array([0, 255, 0]) * 0.45
                ).astype(np.uint8)
                if self.show_yolo_box:
                    self.draw_detection(overlay, detection)
                else:
                    x0, y0, x1, y1 = np.rint(box).astype(int)
                    cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 200, 255), 2)
                if not ui.present(overlay, "Target mask | Initializing FoundationPose"):
                    return None
            shortlist_size = None
            if self.session.supports_shortlist and self.est_refine_iter > 1 and not retry_full:
                shortlist_size = REGISTRATION_SHORTLIST_SIZE
            backend = "shortlist" if shortlist_size is not None else "full"
            started = time.perf_counter()
            initial = self.session.register(
                candidate.rgb,
                candidate.depth,
                candidate.K,
                candidate.mask,
                self.est_refine_iter,
                shortlist_size=shortlist_size,
            )
            elapsed = (time.perf_counter() - started) * 1000
            validation = {"accepted": False}
            if self.session.estimator.pose_last is not None:
                validation = self.validate(
                    initial, candidate.box, candidate.depth, evaluation_K=candidate.K
                )
            if not validation["accepted"]:
                self.session.estimator.pose_last = None
                status = "FoundationPose pose failed projection/depth validation"
                ui.emit(
                    {
                        "event": "registration_rejected",
                        "frame": number,
                        "backend": backend,
                        "validation": validation,
                        "register_ms": elapsed,
                    }
                )
                if shortlist_size is not None:
                    retry_full = True
                    self.session.allow_registration_retry()
                continue
            ui.emit(
                {
                    "event": "registration_accepted",
                    "frame": number,
                    "backend": backend,
                    "detector_confidence": confidence,
                    **mask_info,
                    "validation": validation,
                    "register_ms": elapsed,
                    **redetection_timing(),
                }
            )
            return initial, bgr, number, timestamp, elapsed, validation, "register"
        ui.log(f"No aligned target pose before timeout: {status}")
        return None

    def run(self, ui, recorder, frames, *, warmup_frames=12):
        for _ in range(warmup_frames):
            if ui.closed():
                return
            ui.read_frame()
        recorder.open()
        try:
            while not frames or recorder.tracked_poses < frames:
                registration = self.seek(ui)
                if registration is None:
                    break
                pose, bgr, number, timestamp, elapsed, validation, stage = registration
                target_pose = recorder.write_pose(
                    pose, number, timestamp, stage, elapsed, validation=validation
                )
                if stage == "register":
                    recorder.registrations += 1
                else:
                    recorder.recoveries += 1
                self.session.confirm(pose)
                if recorder.registrations == 1 and stage == "register":
                    recorder.init_ms = elapsed
                if ui.interactive:
                    image = ui.draw(bgr, pose, target_pose)
                    if not ui.present(image, f"Tracking {self.target_name} | Q or Esc to quit"):
                        break
                next_check_at = 0.0
                detection_missing_since = None
                while not frames or recorder.tracked_poses < frames:
                    started = time.perf_counter()
                    timings = {} if getattr(ui, "profile_tracking", False) else None

                    def measure(name, since):
                        if timings is not None:
                            timings[name] = (time.perf_counter() - since) * 1000

                    rgb, depth, new_number, timestamp = ui.read_frame()
                    measure("rgbd_read", started)
                    if getattr(ui, "consume_stream_gap", lambda: False)():
                        self.session.reset_after_stream_gap()
                        recorder.resets += 1
                        ui.emit({"event": "tracking_reset_after_camera_gap"})
                        break
                    if new_number <= number:
                        raise RuntimeError("Camera frame number did not advance")
                    number = new_number
                    stage, validation = "track", None
                    phase = time.perf_counter()
                    detector_gap = detection_missing_since is not None
                    if timings is None:
                        pose = self.session.track(rgb, depth, self.K, recover=detector_gap)
                    else:
                        pose = self.session.track(
                            rgb, depth, self.K, recover=detector_gap, timings_ms=timings
                        )
                    measure("track_one", phase)
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    projection = projected_box(self.K, self.corners, pose)
                    translation_change, rotation_change = pose_delta(
                        self.session.confirmed_pose, pose
                    )
                    change = {"translation_m": translation_change, "rotation_deg": rotation_change}
                    sudden_change = (
                        translation_change > MAX_REVIEW_TRANSLATION_M
                        or rotation_change > MAX_REVIEW_ROTATION_DEG
                    )
                    if (
                        detector_gap
                        or projection is None
                        or sudden_change
                        or started >= next_check_at
                    ):
                        if hasattr(self.detector, "set_reference_box"):
                            self.detector.set_reference_box(projection)
                        phase = time.perf_counter()
                        detection = self.detector.predict(bgr)
                        measure("detector", phase)
                        detection_box = (
                            detection[0]
                            if detection and box_in_view(detection[0], bgr.shape)
                            else None
                        )
                        observed_at = time.monotonic()
                        if detection_box is None and self.detector_grace_s > 0:
                            if not detector_gap:
                                detection_missing_since = observed_at
                                ui.emit(
                                    {
                                        "event": "detector_gap_started",
                                        "frame": number,
                                        "detector": getattr(self.detector, "last_info", {}),
                                    }
                                )
                            if observed_at - detection_missing_since < self.detector_grace_s:
                                # Keep the last confirmed state and withhold unchecked poses until review succeeds.
                                ui.present(bgr, "Target briefly missing | Waiting to validate pose")
                                recorder.duration += time.perf_counter() - started
                                if ui.closed():
                                    break
                                continue
                            ui.emit(
                                {
                                    "event": "detector_gap_expired",
                                    "frame": number,
                                    "detector": getattr(self.detector, "last_info", {}),
                                }
                            )
                        gap_ms = (
                            None
                            if detection_missing_since is None
                            else (observed_at - detection_missing_since) * 1000
                        )
                        detection_missing_since = None
                        phase = time.perf_counter()
                        validation = self.validate(pose, detection_box, depth)
                        measure("validation", phase)
                        recorder.checks += 1
                        next_check_at = started + self.check_period_s
                        if not validation["accepted"]:
                            rejected_validation = validation
                            phase = time.perf_counter()
                            if detector_gap:
                                # This frame was already tracked using the last confirmed state.
                                recovered, recovery_validation = pose, validation
                            elif timings is None:
                                recovered = self.session.track(rgb, depth, self.K, recover=True)
                            else:
                                recovered = self.session.track(
                                    rgb, depth, self.K, recover=True, timings_ms=timings
                                )
                            if not detector_gap:
                                measure("recovery_track", phase)
                                phase = time.perf_counter()
                                recovery_validation = self.validate(recovered, detection_box, depth)
                                measure("recovery_validation", phase)
                            if recovery_validation["accepted"]:
                                pose, validation, stage = recovered, recovery_validation, "recover"
                                translation_change, rotation_change = pose_delta(
                                    self.session.confirmed_pose, pose
                                )
                                change = {
                                    "translation_m": translation_change,
                                    "rotation_deg": rotation_change,
                                }
                                recorder.recoveries += 1
                                ui.emit(
                                    {
                                        "event": "tracking_recovered",
                                        "frame": number,
                                        "rejected_validation": rejected_validation,
                                        "validation": validation,
                                        "backend": "last_confirmed_pose",
                                    }
                                )
                            else:
                                recorder.resets += 1
                                self.session.tracking_lost(time.monotonic())
                                ui.present(bgr, "Pose rejected | Recovering target")
                                recorder.duration += time.perf_counter() - started
                                ui.emit(
                                    {
                                        "event": "tracking_lost",
                                        "frame": number,
                                        "rejected_validation": rejected_validation,
                                        "recovery_validation": recovery_validation,
                                        "fallback": "cached_pose_then_local_then_throttled_register",
                                        "detector": getattr(self.detector, "last_info", {}),
                                    }
                                )
                                break
                        elif gap_ms is not None:
                            stage = "recover"
                            recorder.recoveries += 1
                            ui.emit(
                                {
                                    "event": "detector_gap_recovered",
                                    "frame": number,
                                    "gap_ms": gap_ms,
                                    "validation": validation,
                                }
                            )
                    ms = (time.perf_counter() - started) * 1000
                    if timings is not None:
                        recorder.record_timings(timings)
                        target_pose = recorder.write_pose(
                            pose,
                            number,
                            timestamp,
                            stage,
                            ms,
                            validation=validation,
                            change=change,
                            timings_ms=timings,
                        )
                    else:
                        target_pose = recorder.write_pose(
                            pose, number, timestamp, stage, ms, validation=validation, change=change
                        )
                    recorder.times.append(ms)
                    recorder.translations.append(target_pose[:3, 3])
                    recorder.tracked_poses += 1
                    if validation is not None and validation["accepted"]:
                        self.session.confirm(pose)
                    if ui.interactive:
                        image = ui.draw(bgr, pose, target_pose)
                        ui.present(image, f"Tracking {self.target_name} | Q or Esc to quit")
                    recorder.duration += time.perf_counter() - started
                    if ui.closed():
                        break
                if ui.closed():
                    break
        except KeyboardInterrupt:
            print(json.dumps({"event": "keyboard_interrupt"}), flush=True)
        finally:
            recorder.close()


def box_in_view(box, shape, margin=8):
    x0, y0, x1, y1 = box
    height, width = shape[:2]
    return margin <= x0 < x1 <= width - margin and margin <= y0 < y1 <= height - margin


def projected_box(K, corners, pose):
    points = corners @ pose[:3, :3].T + pose[:3, 3]
    if not np.isfinite(points).all() or np.any(points[:, 2] <= 0):
        return None
    pixels = points @ K.T
    xy = pixels[:, :2] / pixels[:, 2:]
    return np.concatenate((xy.min(axis=0), xy.max(axis=0)))


def box_iou(a, b):
    if a is None or b is None:
        return 0.0
    overlap = np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0)
    intersection = float(np.prod(overlap))
    union = float(np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2])) - intersection
    return intersection / union if union > 0 else 0.0


def validate_pose(
    corners, pose, detection_box, measured_depth, K, render_depth, align_depth, minimum_iou=0.35
):
    overlap = box_iou(projected_box(K, corners, pose), detection_box)
    result = {
        "accepted": False,
        "alignment_iou": overlap,
        "detection_missing": detection_box is None,
        "projection_valid": projected_box(K, corners, pose) is not None,
    }
    if detection_box is None or overlap < minimum_iou:
        return result
    rendered_depth = render_depth(K, measured_depth)
    result.update(align_depth(rendered_depth, measured_depth))
    return result


def pose_delta(reference, candidate):
    reference = np.asarray(reference, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    delta = np.linalg.inv(reference) @ candidate
    cosine = np.clip((np.trace(delta[:3, :3]) - 1) / 2, -1, 1)
    translation = float(np.linalg.norm(delta[:3, 3]))
    return translation, float(np.degrees(np.arccos(cosine)))


def depth_alignment(
    rendered_depth,
    measured_depth,
    min_pixels=128,
    tolerance_m=0.02,
    max_median_error_m=0.015,
    min_inlier_ratio=0.65,
):
    rendered_depth = np.asarray(rendered_depth)
    measured_depth = np.asarray(measured_depth)
    interior = cv2.erode((rendered_depth > 0.001).astype(np.uint8), np.ones((3, 3), np.uint8))
    valid = (interior > 0) & (measured_depth > 0.001)
    pixels = int(np.count_nonzero(valid))
    if pixels < min_pixels:
        return {
            "accepted": False,
            "depth_pixels": pixels,
            "depth_median_error_mm": None,
            "depth_inlier_ratio": None,
        }
    errors = np.abs(rendered_depth[valid] - measured_depth[valid])
    median_error = float(np.median(errors))
    inlier_ratio = float(np.mean(errors <= tolerance_m))
    return {
        "accepted": bool(median_error <= max_median_error_m and inlier_ratio >= min_inlier_ratio),
        "depth_pixels": pixels,
        "depth_median_error_mm": median_error * 1000,
        "depth_inlier_ratio": inlier_ratio,
        "depth_inlier_tolerance_mm": tolerance_m * 1000,
    }
