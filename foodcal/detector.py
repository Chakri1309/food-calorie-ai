"""YOLOv8 detector adapter.

Ultralytics is imported lazily so configuration, nutrition, and tests can run
without PyTorch installed.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Sequence

from PIL import Image

from .config import DetectorConfig, resolve_path
from .models import Box, Detection
from .utils import load_image, slugify

LOGGER = logging.getLogger(__name__)


class DetectorError(RuntimeError):
    """Raised when the detection model cannot be used."""


def _looks_like_remote(value: str) -> bool:
    return value.startswith(("http://", "https://"))


def resolve_weights(value: str, fallback: str | None = None) -> tuple[str, bool]:
    """Return a usable weights reference and whether a fallback is active."""
    if _looks_like_remote(value):
        return value, False

    raw = Path(value)
    if raw.is_absolute():
        if raw.is_file():
            return str(raw), False
        if fallback:
            return fallback, True
        raise FileNotFoundError(f"Detector weights not found: {value}")

    project_path = resolve_path(value)
    if project_path.is_file():
        return str(project_path), False
    if raw.is_file():
        return str(raw), False

    # Bare model names such as yolov8s.pt are Ultralytics download aliases.
    if raw.parent == Path(".") and raw.suffix == ".pt":
        return value, False
    if fallback:
        return fallback, True
    raise FileNotFoundError(f"Detector weights not found: {value}")


def _intersection_area(first: Box, second: Box) -> float:
    x1 = max(first.x1, second.x1)
    y1 = max(first.y1, second.y1)
    x2 = min(first.x2, second.x2)
    y2 = min(first.y2, second.y2)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def deduplicate_detections(
    detections: Sequence[Detection],
    *,
    label_of: Callable[[Detection], str] | None = None,
    iou_threshold: float = 0.45,
    containment_threshold: float = 0.85,
) -> list[Detection]:
    """Drop lower-confidence boxes that duplicate a higher-confidence box.

    YOLO-World often returns a full-plate box in addition to one box per food.
    Standard NMS keeps those because their IoU can sit just below its
    threshold. Limiting this pass to equal labels keeps adjacent curry and
    rice servings intact.
    """
    labels = label_of or (lambda item: item.label)
    kept: list[Detection] = []
    for candidate in sorted(detections, key=lambda item: item.confidence, reverse=True):
        duplicate = False
        for existing in kept:
            if labels(candidate) != labels(existing):
                continue
            if candidate.box.iou(existing.box) >= iou_threshold:
                duplicate = True
                break
            overlap = _intersection_area(candidate.box, existing.box)
            smaller = min(candidate.box.area, existing.box.area)
            if smaller > 0 and overlap / smaller >= containment_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    return kept


class YoloDetector:
    """Thin wrapper around Ultralytics YOLOv8 prediction."""

    def __init__(self, config: DetectorConfig | None = None, prompts: Sequence[str] | None = None):
        self.config = config or DetectorConfig()
        self.prompts = [
            str(prompt).strip()
            for prompt in (prompts or self.config.open_vocab_prompts)
            if str(prompt).strip()
        ]
        self._model: Any | None = None
        self._class_ids: list[int] | None = None
        self.warnings: list[str] = []
        self.fallback_message: str | None = None
        self.used_fallback = False
        self.mode = "custom"

        try:
            self.weights, _ = resolve_weights(self.config.weights)
        except FileNotFoundError:
            self.weights = ""
            self._select_fallback()

        if self.mode != "custom":
            self.used_fallback = True
            self.fallback_message = self._fallback_message()
            self.warnings.append(self.fallback_message)
            LOGGER.warning(self.fallback_message)

    def _select_fallback(self) -> None:
        if self.config.open_vocab and self.prompts:
            try:
                self.weights, _ = resolve_weights(self.config.open_vocab_weights)
                self.mode = "open_vocab"
                return
            except FileNotFoundError:
                LOGGER.warning(
                    "Open-vocabulary weights '%s' were not found; using COCO fallback.",
                    self.config.open_vocab_weights,
                )
        if self.config.fallback_weights:
            self.weights, _ = resolve_weights(self.config.fallback_weights)
            self.mode = "coco"
            return
        raise FileNotFoundError(f"Detector weights not found: {self.config.weights}")

    def _fallback_message(self) -> str:
        if self.mode == "open_vocab":
            return (
                f"Custom detector '{self.config.weights}' was not found; using "
                f"open-vocabulary '{self.weights}'. Zero-shot labels are approximate. "
                "Enable Gemini to verify food names, or train a food detector for accurate results."
            )
        return (
            f"Custom detector '{self.config.weights}' was not found; using "
            f"'{self.weights}'. COCO weights only cover a few food classes. "
            "Train a food detector for accurate results."
        )

    @property
    def backend(self) -> str:
        return "yolov8-world" if self.mode == "open_vocab" else "yolov8"

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise DetectorError(
                "Ultralytics is not installed. Run: pip install -r requirements.txt"
            ) from exc

        try:
            self._model = YOLO(self.weights)
        except Exception as exc:  # noqa: BLE001 - expose a clear setup error
            if self.mode != "open_vocab" or not self.config.fallback_weights:
                raise DetectorError(
                    f"Could not load detector weights '{self.weights}': {exc}"
                ) from exc
            message = (
                f"Open-vocabulary detector '{self.weights}' could not load; using "
                f"'{self.config.fallback_weights}'. Detections will be limited."
            )
            LOGGER.warning(message, exc_info=True)
            self.warnings.append(message)
            self.fallback_message = message
            self.mode = "coco"
            self.weights = self.config.fallback_weights
            try:
                self._model = YOLO(self.weights)
            except Exception as fallback_exc:  # noqa: BLE001
                raise DetectorError(
                    f"Could not load detector weights: {fallback_exc}"
                ) from fallback_exc

        if self.mode == "open_vocab" and self.prompts:
            try:
                self._model.set_classes(self.prompts)
            except Exception as exc:  # noqa: BLE001 - model-specific failure
                raise DetectorError(
                    f"Could not set open-vocabulary food prompts: {exc}"
                ) from exc
        return self._model

    def _resolve_classes(self, names: dict[int, str] | list[str]) -> list[int] | None:
        if not self.config.classes:
            return None
        if isinstance(names, list):
            name_to_id = {str(name): int(index) for index, name in enumerate(names)}
        else:
            name_to_id = {str(name): int(index) for index, name in names.items()}
        wanted = [item for item in self.config.classes if item in name_to_id]
        missing = sorted(set(self.config.classes) - set(wanted))
        if missing:
            LOGGER.warning("Detector class(es) not found in model: %s", ", ".join(missing))
        return [name_to_id[item] for item in wanted] or None

    def detect(self, image: str | Path | Image.Image) -> list[Detection]:
        """Run detection on a PIL image and return normalized detections."""
        pil_image = load_image(image)
        model = self._load()

        predict_args: dict[str, Any] = {
            "source": pil_image,
            "conf": float(self.config.confidence),
            "iou": float(self.config.iou),
            "imgsz": int(self.config.imgsz),
            "max_det": int(self.config.max_det),
            "augment": bool(self.config.tta),
            "verbose": False,
        }
        if self.config.device and self.config.device != "auto":
            predict_args["device"] = self.config.device
        if self._class_ids is None:
            names = getattr(model, "names", {})
            self._class_ids = self._resolve_classes(names) or []
        if self._class_ids:
            predict_args["classes"] = self._class_ids

        results = model.predict(**predict_args)
        if not results:
            return []
        result = results[0]
        names = getattr(result, "names", getattr(model, "names", {}))
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        detections: list[Detection] = []
        tall = pil_image.height
        wide = pil_image.width
        for rank, box in enumerate(boxes):
            class_id = int(box.cls[0].item())
            label = slugify(names[class_id])
            coordinates = [float(value) for value in box.xyxy[0].tolist()]
            detection = Detection(
                index=rank + 1,
                label=label,
                confidence=float(box.conf[0].item()),
                box=Box(*coordinates).clip(wide, tall),
                segmenter="none",
            )
            detections.append(detection)

        detections = deduplicate_detections(detections)
        detections.sort(key=lambda item: item.confidence, reverse=True)
        for index, detection in enumerate(detections, start=1):
            detection.index = index
        return detections
