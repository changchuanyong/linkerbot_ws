"""Target detectors and SAM2 box segmentation adapters."""

import sys


class TargetDetector:
    """YOLO-only or YOLO + ConvNeXt-Tiny target detector; SAM2 supplies the mask."""

    def __init__(
        self,
        weights,
        class_id,
        class_name=None,
        *,
        classifier=None,
        classifier_meta=None,
        classifier_threshold=0.0,
        yolo_confidence=0.60,
        edge_margin=64,
    ):
        if classifier is None:
            from .pipe_yolo import PipeYoloDetector

            self.pipe_engine = PipeYoloDetector(weights, class_id, class_name)
            self.backend = "TensorRT YOLO"
        else:
            from .pipe_yolo_convnext import PipeYoloConvNeXtDetector

            self.pipe_engine = PipeYoloConvNeXtDetector(
                weights,
                classifier,
                class_id,
                class_name,
                classifier_meta=classifier_meta,
                classifier_threshold=classifier_threshold,
                yolo_confidence=yolo_confidence,
                edge_margin=edge_margin,
            )
            self.backend = "TensorRT YOLO11m + ConvNeXt-Tiny"

    def set_reference_box(self, box):
        self.pipe_engine.set_reference_box(box)

    @property
    def last_info(self):
        """Return backend diagnostics for the most recent detector pass."""
        return getattr(self.pipe_engine, "last_info", {})

    def select_class(self, class_id, class_name=None):
        self.pipe_engine.select_class(class_id, class_name)

    def predict(self, bgr, confidence=None):
        if confidence is None:
            return self.pipe_engine.predict(bgr)
        return self.pipe_engine.predict(bgr, confidence)

    def close(self):
        close = getattr(self.pipe_engine, "close", None)
        if close is not None:
            close()


class Sam2Segmenter:
    """SAM2.1 box-prompted mask refinement; builds the predictor lazily on CUDA."""

    def __init__(self, checkpoint, sam2_root):
        if not (sam2_root / "sam2/build_sam.py").is_file():
            raise FileNotFoundError(f"Missing workspace SAM2 source: {sam2_root}")
        sys.path.insert(0, str(sam2_root))
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.predictor = SAM2ImagePredictor(
            build_sam2(
                "configs/sam2.1/sam2.1_hiera_s.yaml",
                str(checkpoint),
                device="cuda",
                apply_postprocessing=False,
            )
        )

    def segment_box(self, image, box):
        import torch

        with torch.inference_mode():
            self.predictor.set_image(image)
            try:
                masks, scores, _ = self.predictor.predict(box=box, multimask_output=False)
            finally:
                self.predictor.reset_predictor()
        return masks[0].astype(bool), float(scores[0])
