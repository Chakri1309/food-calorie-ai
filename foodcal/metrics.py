"""Dependency-light COCO-style detection metrics.

Used by `evaluate.py refine` to compare raw YOLOv8 boxes with boxes refined by
SAM2 masks. Keeping this local avoids a pycocotools dependency and makes the
metric easy to inspect.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .models import Box


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    box: Box


@dataclass(frozen=True)
class Target:
    label: str
    box: Box


def _average_precision(tp: np.ndarray, fp: np.ndarray, n_targets: int) -> float:
    if n_targets == 0:
        return float("nan")
    cumulative_tp = np.cumsum(tp, dtype=np.float64)
    cumulative_fp = np.cumsum(fp, dtype=np.float64)
    recall = cumulative_tp / n_targets
    precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1e-12)

    # 101-point interpolation: the standard COCO AP approximation.
    recall_levels = np.linspace(0.0, 1.0, 101)
    interpolated = []
    for level in recall_levels:
        eligible = precision[recall >= level]
        interpolated.append(float(eligible.max()) if eligible.size else 0.0)
    return float(np.mean(interpolated))


def mean_average_precision(
    predictions: Sequence[Sequence[Prediction]],
    targets: Sequence[Sequence[Target]],
    iou_thresholds: Sequence[float] | None = None,
) -> dict:
    """Compute mAP@50 and mAP@50-95 for detection boxes.

    Inputs are per-image sequences. Predictions must already include their
    confidence scores; NMS is the caller's responsibility.
    """
    if len(predictions) != len(targets):
        raise ValueError("predictions and targets must contain the same number of images")
    thresholds = list(iou_thresholds) if iou_thresholds is not None else [
        round(0.5 + 0.05 * index, 2) for index in range(10)
    ]
    classes = sorted({target.label for image_targets in targets for target in image_targets})
    per_class: dict[str, dict[str, float]] = {}
    aps_by_threshold: dict[float, list[float]] = {threshold: [] for threshold in thresholds}

    for threshold in thresholds:
        for label in classes:
            records: list[tuple[float, int, int]] = []
            n_targets = 0
            for image_index, image_targets in enumerate(targets):
                class_targets = [target for target in image_targets if target.label == label]
                n_targets += len(class_targets)
                class_predictions = sorted(
                    (pred for pred in predictions[image_index] if pred.label == label),
                    key=lambda pred: pred.confidence,
                    reverse=True,
                )
                matched = np.zeros(len(class_targets), dtype=bool)
                for pred in class_predictions:
                    best_iou = 0.0
                    best_index = -1
                    for target_index, target in enumerate(class_targets):
                        if matched[target_index]:
                            continue
                        iou = pred.box.iou(target.box)
                        if iou > best_iou:
                            best_iou = iou
                            best_index = target_index
                    is_match = best_iou >= threshold and best_index >= 0
                    if is_match:
                        matched[best_index] = True
                    records.append((pred.confidence, int(is_match), int(not is_match)))

            records.sort(key=lambda item: item[0], reverse=True)
            tp = np.array([item[1] for item in records], dtype=np.float64)
            fp = np.array([item[2] for item in records], dtype=np.float64)
            ap = _average_precision(tp, fp, n_targets)
            if not np.isnan(ap):
                aps_by_threshold[threshold].append(ap)
                if threshold == 0.5:
                    per_class[label] = {"ap50": round(ap, 4), "targets": n_targets}

    if not classes or not aps_by_threshold[0.5]:
        raise ValueError("No ground-truth boxes found; cannot compute mAP")
    map50 = float(np.mean(aps_by_threshold[0.5]))
    map50_95 = float(np.mean([np.mean(values) for values in aps_by_threshold.values() if values]))
    return {
        "map50": round(map50, 4),
        "map50_95": round(map50_95, 4),
        "per_class": per_class,
        "num_classes": len(classes),
        "num_targets": int(sum(len(items) for items in targets)),
        "num_predictions": int(sum(len(items) for items in predictions)),
        "iou_thresholds": thresholds,
    }
