"""SAM2 segmentation adapter with a safe ellipse fallback.

Detections are used as box prompts, which is the "detection-driven
segmentation" part of the pipeline: SAM only runs on regions the detector
already considers food, reducing false masks and compute.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .config import SegmentationConfig
from .models import Box, Detection
from .utils import load_image

LOGGER = logging.getLogger(__name__)


class SegmenterError(RuntimeError):
    """Raised when segmentation is required but cannot run."""


def _ellipse_mask(box: Box, width: int, height: int) -> np.ndarray:
    mask = Image.new("1", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    x1, y1, x2, y2 = box.as_list()
    draw.ellipse([x1, y1, x2, y2], fill=1)
    return np.asarray(mask, dtype=bool)


def _polygon_mask(polygon: np.ndarray, width: int, height: int) -> np.ndarray:
    mask = Image.new("1", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    points = [(float(x), float(y)) for x, y in polygon.reshape(-1, 2)]
    if len(points) >= 3:
        draw.polygon(points, fill=1)
    return np.asarray(mask, dtype=bool)


class Sam2Segmenter:
    """Prompt SAM2 with detector boxes and attach masks to detections."""

    def __init__(self, config: SegmentationConfig | None = None):
        self.config = config or SegmentationConfig()
        self._model: Any | None = None
        self._failed = False
        self.backend = "sam2"
        self.warnings: list[str] = []

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        if self._failed:
            raise SegmenterError("SAM2 is unavailable in this process")
        try:
            from ultralytics import SAM
        except ImportError as exc:
            self._failed = True
            raise SegmenterError("Ultralytics (with SAM2 support) is not installed") from exc
        try:
            self._model = SAM(self.config.weights)
        except Exception as exc:  # noqa: BLE001 - network/checkpoint problems are common
            self._failed = True
            raise SegmenterError(f"Could not load SAM2 weights '{self.config.weights}': {exc}") from exc
        return self._model

    def _fallback(self, image: Image.Image, detections: list[Detection], reason: str) -> list[Detection]:
        if not self.config.allow_fallback:
            raise SegmenterError(reason)
        self.backend = "ellipse"
        self.warnings.append(f"SAM2 unavailable ({reason}); using ellipse masks inside detector boxes.")
        for detection in detections:
            detection.mask = _ellipse_mask(detection.box, image.width, image.height)
            detection.mask_confidence = 0.25
            detection.segmenter = "ellipse"
        return detections

    def segment(self, image: str | Path | Image.Image, detections: list[Detection]) -> list[Detection]:
        """Return detections enriched with masks."""
        self.warnings = []
        if not detections:
            return detections
        pil_image = load_image(image)

        try:
            model = self._load()
        except SegmenterError as exc:
            return self._fallback(pil_image, detections, str(exc))

        prompt_boxes = [det.box.as_list() for det in detections]
        try:
            results = model.predict(source=pil_image, bboxes=prompt_boxes, verbose=False)
        except Exception as exc:  # noqa: BLE001 - degrade gracefully to ellipse masks
            return self._fallback(pil_image, detections, f"prediction failed: {exc}")

        if not results:
            return self._fallback(pil_image, detections, "no segmentation result returned")
        result = results[0]
        masks = getattr(result, "masks", None)
        polygons = getattr(masks, "xy", None) if masks is not None else None
        if not polygons:
            return self._fallback(pil_image, detections, "SAM2 returned no masks")

        confidences: list[float] = []
        try:
            if getattr(masks, "conf", None) is not None:
                confidences = [float(value) for value in masks.conf.tolist()]
        except (AttributeError, TypeError):
            confidences = []

        polygons = list(polygons)
        if len(polygons) != len(detections):
            # Prompt ordering can be ambiguous with some SAM wrappers. Running
            # each box independently is slower but always maps to the right item.
            LOGGER.warning(
                "SAM2 returned %d masks for %d prompts; retrying prompts individually",
                len(polygons),
                len(detections),
            )
            return self._segment_one_by_one(model, pil_image, detections)

        for position, (detection, polygon) in enumerate(zip(detections, polygons)):
            mask = _polygon_mask(np.asarray(polygon), pil_image.width, pil_image.height)
            if mask.any():
                detection.mask = mask
                detection.mask_confidence = confidences[position] if position < len(confidences) else 1.0
                detection.segmenter = "sam2"
                if self.config.refine_boxes:
                    self._refine_box(detection)
            else:
                detection.mask = _ellipse_mask(detection.box, pil_image.width, pil_image.height)
                detection.mask_confidence = 0.2
                detection.segmenter = "ellipse"

        self.backend = "sam2" if any(det.segmenter == "sam2" for det in detections) else "ellipse"
        return detections

    def _segment_one_by_one(self, model: Any, image: Image.Image, detections: list[Detection]) -> list[Detection]:
        sam_used = False
        for detection in detections:
            try:
                results = model.predict(source=image, bboxes=[detection.box.as_list()], verbose=False)
                masks = getattr(results[0], "masks", None) if results else None
                polygons = getattr(masks, "xy", None) if masks is not None else None
                if not polygons:
                    raise ValueError("no mask")
                mask = _polygon_mask(np.asarray(polygons[0]), image.width, image.height)
                if not mask.any():
                    raise ValueError("empty mask")
                detection.mask = mask
                detection.mask_confidence = 1.0
                detection.segmenter = "sam2"
                sam_used = True
                if self.config.refine_boxes:
                    self._refine_box(detection)
            except Exception as exc:  # noqa: BLE001 - one bad prompt should not kill the meal
                self.warnings.append(f"SAM2 failed for detection #{detection.index}: {exc}")
                detection.mask = _ellipse_mask(detection.box, image.width, image.height)
                detection.mask_confidence = 0.2
                detection.segmenter = "ellipse"
        self.backend = "sam2" if sam_used else "ellipse"
        return detections

    def _refine_box(self, detection: Detection) -> None:
        mask_box = detection.mask_box
        if mask_box is None or detection.box.area <= 0:
            return
        ratio = mask_box.area / detection.box.area
        if self.config.min_mask_box_ratio <= ratio <= 1.25:
            detection.box = mask_box.clip(int(detection.mask.shape[1]), int(detection.mask.shape[0]))

    def pop_warnings(self) -> list[str]:
        warnings = list(self.warnings)
        self.warnings.clear()
        return warnings
