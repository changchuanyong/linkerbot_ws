"""Shared feedback checks for manually held and automatic calibration poses."""
import math

import numpy as np


def add_arguments(parser):
    parser.add_argument("--stable-seconds", type=float, default=0.8)
    parser.add_argument("--max-feedback-age", type=float, default=0.3)
    parser.add_argument("--max-joint-spread", type=float, default=0.005, help="Peak-to-peak rad")
    parser.add_argument("--max-fk-mm", type=float, default=0.3, help="Largest pairwise TCP displacement")
    parser.add_argument("--max-fk-deg", type=float, default=0.05, help="Largest pairwise SO(3) angle")


def validate(parser, args):
    if not all(math.isfinite(v) and v > 0 for v in (
            args.stable_seconds, args.max_feedback_age, args.max_joint_spread,
            args.max_fk_mm, args.max_fk_deg)):
        parser.error("静止检测阈值必须为有限正数")


class Window:
    """Track all feedback, including frames without a usable board observation."""

    def __init__(self, args):
        self.args = args
        self.clear()

    def clear(self):
        self.poses = []
        self.start = self.last = None
        self.joint = self.mm = self.deg = 0.

    def push(self, now, q, transform):
        if (q.shape != (7,) or not np.isfinite(q).all()
                or not np.isfinite(transform).all()):
            self.clear()
            raise ValueError("无效的关节反馈或 FK")
        reason = None
        if self.poses:
            self.low = np.minimum(self.low, q)
            self.high = np.maximum(self.high, q)
            self.joint = float(np.max(self.high - self.low))
            old = np.stack(self.poses)
            distances = np.linalg.norm(old[:, :3, 3] - transform[:3, 3], axis=1)
            self.mm = max(self.mm, float(1000 * distances.max()))
            traces = np.einsum("nij,ij->n", old[:, :3, :3], transform[:3, :3])
            self.deg = max(self.deg, math.degrees(math.acos(float(np.clip((traces.min()-1)/2, -1, 1)))))
            if now - self.last > self.args.max_feedback_age or now < self.last:
                reason = "feedback gap"
            elif self.joint > self.args.max_joint_spread:
                reason = f"joint spread {self.joint:.5f} rad"
            elif self.mm > self.args.max_fk_mm or self.deg > self.args.max_fk_deg:
                reason = f"FK spread {self.mm:.3f} mm / {self.deg:.4f} deg"
            if reason:
                self.clear()
        if not self.poses:
            self.start = now
            self.low = self.high = q.copy()
        self.last = now
        self.poses.append(transform.copy())
        return reason

    @property
    def elapsed(self):
        return self.last - self.start if self.poses else 0.

    def stats(self):
        return dict(duration_s=self.elapsed, feedback_count=len(self.poses),
                    joint_spread_rad=self.joint, fk_span_mm=self.mm, fk_span_deg=self.deg)
