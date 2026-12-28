"""Jointly refine two rigid transforms using the original ChArUco pixels."""
from __future__ import annotations

import numpy as np

from . import charuco_board


def _observations(samples, weighting="raw"):
    """Group by intrinsics so projectPoints runs once per camera model per evaluation."""
    groups = {}
    square_mm = None
    for i, sample in enumerate(samples):
        frames = sample.get("charuco_frames", [])
        if not frames or len(frames) != sample["frames_used"]:
            raise ValueError(f"pose {i} has incomplete ChArUco observations")
        if any(not {"square_mm", "pixels", "ids", "K", "D"}.issubset(f) for f in frames):
            raise ValueError(f"pose {i} is missing corner or camera data")
        if weighting == "median":
            # A pixel median is only meaningful for a single camera model.
            if any(not np.array_equal(f[key], frames[0][key])
                   for f in frames for key in ("K", "D", "square_mm")):
                raise ValueError(f"pose {i} has mixed intrinsics or target sizes")
            points = {}
            for frame in frames:
                if charuco_board.correspondences(frame["pixels"], frame["ids"], frame["square_mm"]) is None:
                    raise ValueError(f"invalid corners at pose {i}")
                for cid, pixel in zip(frame["ids"], frame["pixels"]):
                    points.setdefault(cid, []).append(pixel)
            frames = [dict(frames[0], ids=list(points), pixels=[np.median(v, axis=0) for v in points.values()])]
        for frame in frames:
            if square_mm is None:
                square_mm = frame["square_mm"]
            if frame["square_mm"] != square_mm or not np.isfinite(square_mm) or square_mm <= 0:
                raise ValueError("invalid or inconsistent ChArUco scale")
            pair = charuco_board.correspondences(frame["pixels"], frame["ids"], square_mm)
            if pair is None:
                raise ValueError(f"pose {i} has invalid ChArUco corners")
            K = np.asarray(frame["K"], dtype=float).reshape(3, 3)
            D = np.asarray(frame["D"], dtype=float).ravel()
            if (not np.isfinite(K).all() or not np.isfinite(D).all()
                    or K[0, 0] <= 0 or K[1, 1] <= 0 or D.size not in (0, 4, 5, 8)):
                raise ValueError(f"pose {i} has invalid intrinsics")
            key = (tuple(K.ravel()), tuple(D))
            groups.setdefault(key, []).append((np.full(len(pair[0]), i), *pair))
    for (k, d), rows in groups.items():
        indices, xyz, pixels = (np.concatenate(items) for items in zip(*rows))
        yield np.reshape(k, (3, 3)), np.array(d) if d else None, indices, xyz, pixels


def pixel_rms(cv2, samples, X, Y):
    """Compare strategies on the same full-resolution, unaggregated observations."""
    poses = np.linalg.inv(X) @ np.stack([s["T_base_ee"] for s in samples]) @ Y
    errors = []
    for K, D, indices, xyz, pixels in _observations(samples):
        T = poses[indices]
        camera = np.einsum("nij,nj->ni", T[:, :3, :3], xyz) + T[:, :3, 3]
        if not np.isfinite(camera).all() or np.any(camera[:, 2] <= 0):
            raise ValueError("invalid camera depth")
        uv = cv2.projectPoints(camera, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
        errors.append(np.sum((uv - pixels)**2, axis=1))
    return float(np.sqrt(np.mean(np.concatenate(errors))))


def refine(cv2, samples, X0, Y0, report, weighting="raw"):
    """Minimize pixel residuals of inv(X) @ T_base_ee[i] @ Y over all accepted frames.

    One stationary FK pose per sample. The 12 unknowns are local rotation
    vectors and translations for X (base <- camera) and Y (EE <- board).
    Intrinsics, distortion, board dimensions and robot poses stay fixed.
    """
    from scipy.optimize import least_squares

    if weighting not in ("raw", "equal", "median"):
        raise ValueError("unknown weighting")
    groups = list(_observations(samples, weighting))
    poses = np.stack([s["T_base_ee"] for s in samples])
    count = sum(len(g[2]) for g in groups)
    indices = np.concatenate([g[2] for g in groups])
    counts = np.bincount(indices)
    # Weight the robust cost itself. Scaling residuals would change the outlier threshold.
    weights = np.repeat(counts.mean() / counts[indices], 2) if weighting == "equal" else 1.

    def weighted_soft_l1(z):
        root = np.sqrt(1. + z)
        return weights * np.array([2 * (root - 1), 1 / root, -0.5 / root**3])

    report.update(weighting=weighting, poses=len(samples), frames=sum(s["frames_used"] for s in samples),
                  corners=count, loss="soft_l1", f_scale_px=1.0)

    # A static pose projects each corner once per camera model. Expand back to
    # every measurement for the robust loss, preserving per-frame residuals.
    compact = []
    for K, D, idx, xyz, uv in groups:
        _, first, inverse = np.unique(np.column_stack((idx, xyz)), axis=0,
                                      return_index=True, return_inverse=True)
        compact.append((K, D, idx[first], xyz[first], uv, inverse.ravel()))

    def update(seed, delta):
        out = seed.copy()
        out[:3, :3] = cv2.Rodrigues(delta[:3])[0] @ seed[:3, :3]
        out[:3, 3] += delta[3:]
        return out

    def residual(delta, *, check=False):
        X, Y = update(X0, delta[:6]), update(Y0, delta[6:])
        board_in_camera = np.linalg.inv(X) @ poses @ Y
        errors = []
        for K, D, indices, xyz, pixels, inverse in compact:
            T = board_in_camera[indices]
            camera_xyz = np.einsum("nij,nj->ni", T[:, :3, :3], xyz) + T[:, :3, 3]
            if not np.isfinite(camera_xyz).all() or np.any(camera_xyz[:, 2] <= 1e-6):
                if check:
                    raise ValueError("invalid or non-positive corner depth")
                return np.full(count * 2, 1e6)
            projected, _ = cv2.projectPoints(camera_xyz, np.zeros(3), np.zeros(3), K, D)
            errors.append((projected.reshape(-1, 2)[inverse] - pixels).ravel())
        return np.concatenate(errors)

    start = np.zeros(12)
    before = residual(start, check=True)
    # scipy soft_l1 with f_scale=1, summed over pixel components.
    report.update(initial_rms_px=float(np.linalg.norm(before) / np.sqrt(count)),
                  initial_cost=float(np.sum(weights * (np.hypot(1., before) - 1.))))
    result = least_squares(residual, start, method="trf", x_scale="jac",
                           loss=weighted_soft_l1 if weighting == "equal" else report["loss"], f_scale=report["f_scale_px"], max_nfev=100)
    after = residual(result.x, check=True)
    if not np.isfinite(after).all() or not np.isfinite(result.cost):
        raise ValueError("non-finite optimization result")
    # Finite differences introduce small nonzero singular values even for
    # unobservable directions, e.g. repeated views of a single arm pose.
    # Normalize each rotation/translation column to unit norm before comparing scales.
    norms = np.linalg.norm(result.jac, axis=0)
    normalized = result.jac / np.where(norms > 0, norms, 1.)
    singular = np.linalg.svd(normalized, compute_uv=False)
    tolerance = np.sqrt(np.finfo(float).eps) * singular[0]
    report.update(normalized_singular_values=singular.tolist(),
                  normalized_sigma_min=float(singular[-1]),
                  normalized_condition=float(singular[0] / singular[-1]) if singular[-1] > 0 else None,
                  candidate_rms_px=float(np.linalg.norm(after) / np.sqrt(count)),
                  candidate_cost=float(result.cost), evaluations=int(result.nfev),
                  rank=int(np.count_nonzero(singular > tolerance)), message=result.message)
    if not result.success or report["rank"] < 12:
        raise ValueError("optimization failed to converge or parameter Jacobian lacks full rank")
    if result.cost >= report["initial_cost"] or report["candidate_rms_px"] > report["initial_rms_px"]:
        raise ValueError("no improvement in robust cost or increased pixel RMS")
    return update(X0, result.x[:6]), update(Y0, result.x[6:])
