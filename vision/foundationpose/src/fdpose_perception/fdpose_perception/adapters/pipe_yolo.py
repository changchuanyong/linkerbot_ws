"""YOLO11 TensorRT detection restricted to the configured DN110 part class."""

from pathlib import Path
import os
import time
import json
import cv2
import numpy as np


class PipeYoloDetector:
    def __init__(self, weights, class_id, class_name=None):
        try:
            from .pipe_trt_session import TensorRTSession

            classes = Path(weights).parent.parent / "classes.txt"
            root = Path(os.environ.get("FDPOSE_ROOT", Path(__file__).resolve().parents[4]))
            if not classes.is_file():
                classes = root / "assets/weights/pipe_yolo/classes.txt"
            self.session = TensorRTSession(weights, classes=classes)
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Install the TensorRT Python bindings in the fdpose Conda environment."
            ) from exc
        self.weights = weights
        self.names = self.session.names
        self.select_class(class_id, class_name)

    def select_class(self, class_id, class_name=None):
        """Switch the detected class without rebuilding the TensorRT session."""
        if not 0 <= class_id < len(self.names):
            raise ValueError(
                f"Class {class_id} is outside 0..{len(self.names) - 1} in {self.weights}"
            )
        name = class_name or self.names[class_id]
        if self.names[class_id] != name:
            raise ValueError(
                f"Class {class_id} is {self.names[class_id]!r} in {self.weights}, not {name!r}"
            )
        self.class_id = class_id
        self.class_name = name
        self.reference_box = None
        self.last_ms = None
        self.last_candidates = []
        print(
            json.dumps(
                {
                    "event": "target_detector",
                    "backend": "TensorRT-FP16",
                    "weights": str(self.weights),
                    "class_id": class_id,
                    "class_name": name,
                }
            ),
            flush=True,
        )

    def set_reference_box(self, box):
        self.reference_box = None if box is None else np.asarray(box, dtype=float)

    def predict(self, bgr, confidence=0.50):
        h, w = bgr.shape[:2]
        scale = min(640 / w, 640 / h)
        nw, nh = round(w * scale), round(h * scale)
        dw, dh = (640 - nw) / 2, (640 - nh) / 2
        image = cv2.copyMakeBorder(
            cv2.resize(bgr, (nw, nh)),
            round(dh - 0.1),
            round(dh + 0.1),
            round(dw - 0.1),
            round(dw + 0.1),
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        tensor = (
            np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
        )
        started = time.perf_counter()
        raw = self.session.run(None, {self.session.get_inputs()[0].name: tensor})[0]
        self.last_ms = (time.perf_counter() - started) * 1000
        if raw.shape != (1, 12, 8400):
            raise ValueError(f"Unexpected pipe YOLO output: {raw.shape}")
        pred = raw[0].T
        classes = pred[:, 4:].argmax(axis=1)
        scores = pred[:, 4 + self.class_id]
        valid = np.isfinite(pred).all(axis=1) & (classes == self.class_id) & (scores >= confidence)
        ids = np.flatnonzero(valid)
        self.last_candidates = []
        if not len(ids):
            return None
        # Start with the highest-confidence instance; during tracking only accept
        # detections overlapping the projected tracked object, to avoid switching
        # between same-class pipes whose confidence ranking changes each frame.
        if self.reference_box is not None:
            candidates = pred[ids]
            boxes = (
                np.c_[
                    candidates[:, :2] - candidates[:, 2:4] / 2,
                    candidates[:, :2] + candidates[:, 2:4] / 2,
                ]
                - [dw, dh, dw, dh]
            ) / scale
            lo = np.maximum(boxes[:, :2], self.reference_box[:2])
            hi = np.minimum(boxes[:, 2:], self.reference_box[2:])
            intersection = np.maximum(hi - lo, 0).prod(axis=1)
            area = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=1)
            reference_area = np.maximum(self.reference_box[2:] - self.reference_box[:2], 0).prod()
            overlap = intersection / np.maximum(area + reference_area - intersection, 1e-9)
            ids = ids[overlap >= 0.20]

        def to_box(row):
            box = (np.r_[row[:2] - row[2:4] / 2, row[:2] + row[2:4] / 2] - [dw, dh, dw, dh]) / scale
            box[[0, 2]] = np.clip(box[[0, 2]], 0, w)
            box[[1, 3]] = np.clip(box[[1, 3]], 0, h)
            return box

        def inside_frame(box, margin=2):
            return (
                box[0] >= margin
                and box[1] >= margin
                and box[2] <= w - margin
                and box[3] <= h - margin
            )

        # Registration rejects masks cut by the frame, so with several same-class
        # pipes in view prefer a fully visible one over a clipped higher score.
        ranked = ids[np.argsort(-scores[ids])]
        for i in [i for i in ranked if inside_frame(to_box(pred[i]))] or ranked:
            box = to_box(pred[i])
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            self.last_candidates = [
                {
                    "class_id": self.class_id,
                    "class_name": self.names[self.class_id],
                    "confidence": float(scores[i]),
                    "xyxy": box.tolist(),
                }
            ]
            return box, float(scores[i]), None
        return None
