"""YOLO11m + ConvNeXt-Tiny detector for FoundationPose registration.

YOLO proposes boxes, ConvNeXt-Tiny decides the final class.  The detector keeps
YOLO's class prediction only as diagnostic information and never filters a box
by that prediction before the ConvNeXt pass; this lets ConvNeXt recover boxes
whose location is correct but whose YOLO class is wrong.
"""

from pathlib import Path
import hashlib
import json
import math
import time
from types import SimpleNamespace

import cv2
import numpy as np

from .pipe_trt_session import Cuda, TensorRTSession


class ConvNeXtTensorRT:
    """Small dynamic-batch TensorRT runner for the exported ConvNeXt classifier."""

    def __init__(self, engine, metadata=None):
        import tensorrt as trt

        self.path = Path(engine)
        self.meta_path = Path(metadata) if metadata else self.path.with_suffix(".json")
        self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.names = list(self.meta["classes"])
        self.size = int(self.meta["input_size"])
        self.max_batch = int(self.meta["crop_batch"][-1])
        payload = self.path.read_bytes()
        expected = self.meta.get("engine_sha256")
        actual = hashlib.sha256(payload).hexdigest()
        if expected and actual != expected:
            raise ValueError(f"ConvNeXt engine checksum mismatch: {self.path}")

        self.trt = trt
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.cuda = Cuda()
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(payload)
        if self.engine is None:
            raise RuntimeError(f"Cannot deserialize ConvNeXt engine: {self.path}")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Cannot create ConvNeXt TensorRT execution context")
        self.stream = __import__("ctypes").c_void_p()
        self.allocations = []
        self.cuda.check(self.cuda.lib.cudaStreamCreate(__import__("ctypes").byref(self.stream)))

        inputs = []
        outputs = []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            (inputs if mode == trt.TensorIOMode.INPUT else outputs).append(name)
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("ConvNeXt engine must have one input and one output")
        self.input_name, self.output_name = inputs[0], outputs[0]
        input_shape = tuple(self.engine.get_tensor_shape(self.input_name))
        output_shape = tuple(self.engine.get_tensor_shape(self.output_name))
        if input_shape != (-1, 3, self.size, self.size):
            raise ValueError(f"Unexpected ConvNeXt input shape: {input_shape}")
        if output_shape != (-1, len(self.names)):
            raise ValueError(f"Unexpected ConvNeXt output shape: {output_shape}")
        for name in (self.input_name, self.output_name):
            if self.engine.get_tensor_dtype(name) != trt.float32:
                raise ValueError(f"ConvNeXt tensor must be float32: {name}")
            if self.engine.get_tensor_format(name) != trt.TensorFormat.LINEAR:
                raise ValueError(f"ConvNeXt tensor must be linear: {name}")

        profile = self.engine.get_tensor_profile_shape(self.input_name, 0)
        actual_batch = [int(shape[0]) for shape in profile]
        expected_batch = [int(x) for x in self.meta["crop_batch"]]
        if actual_batch != expected_batch:
            raise ValueError(f"ConvNeXt batch profile {actual_batch} != metadata {expected_batch}")
        self.input_host = np.empty((self.max_batch, 3, self.size, self.size), np.float32)
        self.output_host = np.empty((self.max_batch, len(self.names)), np.float32)
        self.input_device = self._allocate(self.input_name, self.input_host.nbytes)
        self.output_device = self._allocate(self.output_name, self.output_host.nbytes)
        if not self.context.set_tensor_address(self.input_name, self.input_device.value):
            raise RuntimeError("Cannot bind ConvNeXt input")
        if not self.context.set_tensor_address(self.output_name, self.output_device.value):
            raise RuntimeError("Cannot bind ConvNeXt output")

    def _allocate(self, name, nbytes):
        device = self.cuda.malloc(nbytes)
        self.allocations.append(device)
        return device

    def predict(self, batch):
        batch = np.ascontiguousarray(batch, dtype=np.float32)
        n = len(batch)
        if not 1 <= n <= self.max_batch or batch.shape != (n, 3, self.size, self.size):
            raise ValueError(f"Unexpected ConvNeXt batch shape: {batch.shape}")
        if not self.context.set_input_shape(self.input_name, (n, 3, self.size, self.size)):
            raise RuntimeError("Cannot set ConvNeXt dynamic batch shape")
        np.copyto(self.input_host[:n], batch)
        C = __import__("ctypes")
        self.cuda.check(
            self.cuda.lib.cudaMemcpyAsync(
                self.input_device,
                C.c_void_p(self.input_host.ctypes.data),
                batch.nbytes,
                1,
                self.stream,
            )
        )
        if not self.context.execute_async_v3(stream_handle=self.stream.value):
            raise RuntimeError("ConvNeXt TensorRT execution failed")
        self.cuda.check(
            self.cuda.lib.cudaMemcpyAsync(
                C.c_void_p(self.output_host.ctypes.data),
                self.output_device,
                n * len(self.names) * 4,
                2,
                self.stream,
            )
        )
        self.cuda.check(self.cuda.lib.cudaStreamSynchronize(self.stream))
        return self.output_host[:n].copy()

    def close(self):
        if not getattr(self, "cuda", None):
            return
        try:
            if self.stream:
                self.cuda.lib.cudaStreamSynchronize(self.stream)
        finally:
            self.context = None
            self.engine = None
            self.runtime = None
            for allocation in self.allocations:
                self.cuda.lib.cudaFree(allocation)
            self.allocations = []
            if self.stream:
                self.cuda.lib.cudaStreamDestroy(self.stream)
                self.stream = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _crop_rgb(bgr, box, size, padding, pad_value):
    x1, y1, x2, y2 = map(float, box)
    dx, dy = (x2 - x1) * padding, (y2 - y1) * padding
    height, width = bgr.shape[:2]
    patch = bgr[
        max(0, math.floor(y1 - dy)) : min(height, math.ceil(y2 + dy)),
        max(0, math.floor(x1 - dx)) : min(width, math.ceil(x2 + dx)),
    ]
    if patch.size == 0:
        raise ValueError(f"Empty ConvNeXt crop for box {box}")
    ph, pw = patch.shape[:2]
    scale = size / max(ph, pw)
    nw, nh = max(1, round(pw * scale)), max(1, round(ph * scale))
    resized = cv2.resize(
        patch, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )
    canvas = np.full((size, size, 3), pad_value, dtype=np.uint8)
    left, top = (size - nw) // 2, (size - nh) // 2
    canvas[top : top + nh, left : left + nw] = resized[:, :, ::-1]
    return canvas


def _prepare(crops, meta):
    data = np.stack(crops).transpose(0, 3, 1, 2).astype(np.float32) / np.float32(255)
    mean = np.asarray(meta["mean"], dtype=np.float32)[None, :, None, None]
    std = np.asarray(meta["std"], dtype=np.float32)[None, :, None, None]
    return np.ascontiguousarray((data - mean) / std)


def _softmax(logits):
    logits = logits - np.max(logits, axis=1, keepdims=True)
    values = np.exp(logits)
    return values / np.maximum(values.sum(axis=1, keepdims=True), 1e-12)


def _iou(one, many):
    lo = np.maximum(one[:2], many[:, :2])
    hi = np.minimum(one[2:], many[:, 2:])
    intersection = np.maximum(hi - lo, 0).prod(axis=1)
    area_one = np.maximum(one[2:] - one[:2], 0).prod()
    area_many = np.maximum(many[:, 2:] - many[:, :2], 0).prod(axis=1)
    return intersection / np.maximum(area_one + area_many - intersection, 1e-9)


def _nms(boxes, scores, classes, threshold=0.45):
    keep = []
    for class_id in np.unique(classes):
        ids = np.flatnonzero(classes == class_id)
        ids = ids[np.argsort(-scores[ids], kind="stable")]
        while len(ids):
            first = ids[0]
            keep.append(int(first))
            ids = ids[1:][_iou(boxes[first], boxes[ids[1:]]) <= threshold]
    return np.asarray(keep, dtype=int)


class PipeYoloConvNeXtDetector:
    """FoundationPose detector adapter using YOLO boxes and ConvNeXt classes."""

    def __init__(
        self,
        weights,
        classifier,
        class_id,
        class_name=None,
        classifier_meta=None,
        classifier_threshold=0.0,
        yolo_confidence=0.60,
        edge_margin=64,
    ):
        self.yolo = TensorRTSession(weights, classes=Path(weights).parent.parent / "classes.txt")
        self.classifier = ConvNeXtTensorRT(classifier, classifier_meta)
        self.names = self.yolo.names
        if tuple(self.names) != tuple(self.classifier.names):
            raise ValueError("YOLO and ConvNeXt must have the same class names in the same order")
        self.classifier_threshold = float(classifier_threshold)
        self.yolo_confidence = float(yolo_confidence)
        self.edge_margin = int(edge_margin)
        self.select_class(class_id, class_name)
        if not 0 <= self.classifier_threshold <= 1:
            raise ValueError("classifier_threshold must be between 0 and 1")
        if self.yolo_confidence < 0:
            raise ValueError("yolo_confidence must be nonnegative")
        self.reference_box = None
        self.last_info = {}

    def select_class(self, class_id, class_name=None):
        if not 0 <= class_id < len(self.names):
            raise ValueError(f"Class {class_id} is outside 0..{len(self.names) - 1}")
        if class_name is not None and class_name != self.names[class_id]:
            raise ValueError(
                f"Target name {class_name!r} does not match model class {self.names[class_id]!r}"
            )
        self.class_id = int(class_id)
        self.class_name = self.names[self.class_id]
        self.classifier_class_name = self.classifier.names[self.class_id]
        self.reference_box = None
        print(
            json.dumps(
                {
                    "event": "hybrid_target_detector",
                    "backend": "TensorRT YOLO11m + ConvNeXt-Tiny",
                    "class_id": self.class_id,
                    "yolo_class_name": self.class_name,
                    "classifier_class_name": self.classifier_class_name,
                    "yolo_confidence": self.yolo_confidence,
                    "classifier_threshold": self.classifier_threshold,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    def set_reference_box(self, box):
        self.reference_box = None if box is None else np.asarray(box, dtype=float)

    def _yolo_candidates(self, bgr, confidence, *, use_reference=True, edge_margin=None):
        height, width = bgr.shape[:2]
        scale = min(640 / width, 640 / height)
        nw, nh = round(width * scale), round(height * scale)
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
        raw = self.yolo.run(None, {self.yolo.get_inputs()[0].name: tensor})[0]
        yolo_ms = (time.perf_counter() - started) * 1000
        if raw.shape != (1, 4 + len(self.names), 8400):
            raise ValueError(f"Unexpected YOLO output shape: {raw.shape}")
        pred = raw[0].T
        classes = pred[:, 4:].argmax(axis=1)
        scores = pred[np.arange(len(pred)), 4 + classes]
        valid = np.isfinite(pred).all(axis=1) & (scores >= confidence)
        pred, classes, scores = pred[valid], classes[valid], scores[valid]
        confidence_candidate_count = len(pred)
        if not len(pred):
            return [], yolo_ms, {"confidence_candidate_count": 0, "edge_candidate_count": 0}
        order = np.argsort(-scores, kind="stable")[:30000]
        pred, classes, scores = pred[order], classes[order], scores[order]
        boxes = np.c_[pred[:, :2] - pred[:, 2:4] / 2, pred[:, :2] + pred[:, 2:4] / 2]
        boxes = (boxes - [dw, dh, dw, dh]) / scale
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height)
        keep = _nms(boxes, scores, classes)
        candidates = []
        edge_candidate_count = 0
        margin = self.edge_margin if edge_margin is None else int(edge_margin)
        for index in keep:
            box = boxes[index]
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            if box[0] < margin or box[1] < 1 or box[2] > width - margin or box[3] > height - 1:
                continue
            edge_candidate_count += 1
            if (
                use_reference
                and self.reference_box is not None
                and _iou(self.reference_box, box[None, :])[0] < 0.20
            ):
                continue
            candidates.append(
                {
                    "box": box,
                    "yolo_class_id": int(classes[index]),
                    "yolo_confidence": float(scores[index]),
                }
            )
        candidates.sort(key=lambda item: -item["yolo_confidence"])
        stats = {
            "confidence_candidate_count": confidence_candidate_count,
            "edge_candidate_count": edge_candidate_count,
            "reference_candidate_count": len(candidates),
        }
        return candidates[:32], yolo_ms, stats

    def _classify_candidates(self, bgr, candidates, yolo_ms, stats):
        if not candidates:
            return None, {
                "yolo_ms": yolo_ms,
                "classifier_ms": 0.0,
                "candidate_count": 0,
                "accepted_count": 0,
                **stats,
            }
        crops = [
            _crop_rgb(
                bgr,
                item["box"],
                self.classifier.size,
                float(self.classifier.meta["crop_padding"]),
                int(self.classifier.meta["pad_value"]),
            )
            for item in candidates
        ]
        logits = []
        started = time.perf_counter()
        for start in range(0, len(crops), self.classifier.max_batch):
            logits.append(
                self.classifier.predict(
                    _prepare(crops[start : start + self.classifier.max_batch], self.classifier.meta)
                )
            )
        probabilities = _softmax(np.concatenate(logits, axis=0))
        classifier_ms = (time.perf_counter() - started) * 1000
        ranked = []
        for item, probs in zip(candidates, probabilities):
            top = int(np.argmax(probs))
            score = float(probs[top])
            if top != self.class_id or score < self.classifier_threshold:
                continue
            ranked.append((score, item["yolo_confidence"], item, top))
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        info = {
            "yolo_ms": yolo_ms,
            "classifier_ms": classifier_ms,
            "candidate_count": len(candidates),
            "accepted_count": len(ranked),
            **stats,
        }
        if not ranked:
            return None, info
        score, yolo_score, item, top = ranked[0]
        info.update(
            {
                "yolo_class_id": item["yolo_class_id"],
                "yolo_confidence": yolo_score,
                "classifier_class_id": top,
                "classifier_class_name": self.classifier.names[top],
                "classifier_confidence": score,
            }
        )
        return (item["box"], score, None), info

    def predict(self, bgr, confidence=None):
        confidence = self.yolo_confidence if confidence is None else float(confidence)
        candidates, yolo_ms, stats = self._yolo_candidates(bgr, confidence)
        detection, info = self._classify_candidates(bgr, candidates, yolo_ms, stats)
        if detection is not None:
            self.last_info = info
            return detection

        # A fast-moving target can leave the projected pose box between detector
        # checks. Retry only on misses, removing the hard IoU gate and relaxing
        # confidence/edge filters; FoundationPose validation remains the safety gate.
        fallback_confidence = min(confidence, 0.35)
        needs_fallback = self.reference_box is not None or confidence > fallback_confidence
        if needs_fallback:
            fallback, fallback_yolo_ms, fallback_stats = self._yolo_candidates(
                bgr, fallback_confidence, use_reference=False, edge_margin=0
            )
            fallback_detection, fallback_info = self._classify_candidates(
                bgr, fallback, fallback_yolo_ms, fallback_stats
            )
            fallback_info.update(
                {
                    "fallback_used": True,
                    "fallback_confidence": fallback_confidence,
                    "initial_candidate_count": info["candidate_count"],
                    "initial_accepted_count": info["accepted_count"],
                    "initial_reference_candidate_count": stats.get("reference_candidate_count", 0),
                }
            )
            self.last_info = fallback_info
            return fallback_detection

        self.last_info = info
        return None

    def close(self):
        if getattr(self, "classifier", None) is not None:
            self.classifier.close()
        if getattr(self, "yolo", None) is not None:
            self.yolo.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
