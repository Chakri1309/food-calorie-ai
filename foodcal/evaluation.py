"""Training-free evaluation helpers for detection, refinement, and calories."""

from __future__ import annotations

import csv
import logging
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

from .config import Config
from .metrics import Prediction, Target, mean_average_precision
from .models import Box, Detection
from .utils import load_image, slugify

LOGGER = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class DatasetItem:
    image: Path
    targets: list[Target]


def _split_paths(root: Path, value: str | list[str]) -> list[Path]:
    values = value if isinstance(value, list) else [value]
    paths: list[Path] = []
    for entry in values:
        candidate = Path(entry)
        if not candidate.is_absolute():
            candidate = root / candidate
        if candidate.is_dir():
            paths.extend(sorted(path for path in candidate.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES))
        elif candidate.is_file() and candidate.suffix.lower() == ".txt":
            for line in candidate.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    image = Path(line)
                    paths.append(image if image.is_absolute() else root / image)
        elif candidate.is_file() and candidate.suffix.lower() in IMAGE_SUFFIXES:
            paths.append(candidate)
        else:
            raise FileNotFoundError(f"Dataset split path not found or unsupported: {candidate}")
    return sorted(dict.fromkeys(paths))


def _label_path(image_path: Path, root: Path) -> Path:
    try:
        relative = image_path.resolve().relative_to(root.resolve())
    except ValueError:
        relative = Path(image_path.name)
    parts = list(relative.parts)
    if "images" in parts:
        parts[parts.index("images")] = "labels"
        return (root / Path(*parts)).with_suffix(".txt")
    return image_path.with_suffix(".txt")


def load_yolo_split(
    data_yaml: str | Path,
    split: str = "val",
    limit: int | None = None,
) -> tuple[list[DatasetItem], dict[int, str], Path]:
    """Load a YOLO-format split without requiring the Ultralytics trainer."""
    yaml_path = Path(data_yaml)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {yaml_path}")
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    if split not in data:
        raise KeyError(f"Split '{split}' is not present in {yaml_path}")

    root_value = data.get("path") or "."
    root = Path(root_value)
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()

    names_value = data.get("names")
    if isinstance(names_value, list):
        names = {index: str(name) for index, name in enumerate(names_value)}
    elif isinstance(names_value, dict):
        names = {int(index): str(name) for index, name in names_value.items()}
    else:
        raise ValueError("Dataset YAML must define 'names' as a list or mapping")

    images = _split_paths(root, data[split])
    if limit is not None:
        images = images[: max(0, int(limit))]
    if not images:
        raise ValueError(f"No images found for split '{split}' in {yaml_path}")

    items: list[DatasetItem] = []
    for image_path in images:
        with Image.open(image_path) as image:
            width, height = image.size
        label_path = _label_path(image_path, root)
        targets: list[Target] = []
        if label_path.is_file():
            for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
                parts = line.split()
                if not parts:
                    continue
                if len(parts) != 5:
                    LOGGER.warning("Skipping malformed label line %s:%s", label_path, line_number)
                    continue
                try:
                    class_id = int(float(parts[0]))
                    x_center, y_center, box_width, box_height = (float(value) for value in parts[1:])
                except ValueError:
                    LOGGER.warning("Skipping non-numeric label line %s:%s", label_path, line_number)
                    continue
                if class_id not in names:
                    LOGGER.warning("Skipping unknown class id %s in %s", class_id, label_path)
                    continue
                x1 = max(0.0, (x_center - box_width / 2) * width)
                y1 = max(0.0, (y_center - box_height / 2) * height)
                x2 = min(float(width), (x_center + box_width / 2) * width)
                y2 = min(float(height), (y_center + box_height / 2) * height)
                if x2 <= x1 or y2 <= y1:
                    continue
                targets.append(Target(label=slugify(names[class_id]), box=Box(x1, y1, x2, y2)))
        items.append(DatasetItem(image=image_path, targets=targets))
    return items, names, root


def detection_validation(
    weights: str,
    data_yaml: str | Path,
    split: str = "val",
    imgsz: int = 640,
    batch: int = 16,
    device: str = "auto",
) -> dict[str, Any]:
    """Standard Ultralytics validation (mAP50, mAP50-95, precision, recall)."""
    from ultralytics import YOLO

    model = YOLO(weights)
    kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "split": split,
        "imgsz": imgsz,
        "batch": batch,
        "plots": False,
        "verbose": True,
    }
    if device and device != "auto":
        kwargs["device"] = device
    metrics = model.val(**kwargs)
    results = {
        key: float(value)
        for key, value in metrics.results_dict.items()
        if isinstance(value, (int, float, np.floating, np.integer))
    }
    return {
        "method": "ultralytics_validation",
        "weights": str(weights),
        "data": str(data_yaml),
        "split": split,
        "metrics": results,
        "speed_ms": {
            key: float(value)
            for key, value in getattr(metrics, "speed", {}).items()
            if isinstance(value, (int, float, np.floating))
        },
    }


def refine_benchmark(
    config: Config,
    data_yaml: str | Path,
    split: str = "val",
    limit: int | None = None,
    conf: float = 0.001,
    iou: float = 0.70,
) -> dict[str, Any]:
    """Compare raw YOLOv8 boxes with SAM2-mask-refined boxes on one split.

    This is the measurement behind the "mask refinement improves mAP" claim.
    It is not guaranteed to improve on every dataset: enable
    ``segmentation.refine_boxes`` only when this benchmark says so.
    """
    from .detector import YoloDetector
    from .segmenter import Sam2Segmenter

    items, names, root = load_yolo_split(data_yaml, split=split, limit=limit)
    detector_cfg = replace(
        config.detector,
        confidence=conf,
        iou=iou,
        tta=False,
    )
    segmentation_cfg = replace(
        config.segmentation,
        enabled=True,
        refine_boxes=True,
        allow_fallback=False,
    )
    detector = YoloDetector(detector_cfg)
    segmenter = Sam2Segmenter(segmentation_cfg)

    raw_predictions: list[list[Prediction]] = []
    refined_predictions: list[list[Prediction]] = []
    raw_targets: list[list[Target]] = []
    warnings: list[str] = []
    started = time.perf_counter()

    for number, item in enumerate(items, start=1):
        image = load_image(item.image)
        detections = detector.detect(image)
        refined_detections = [
            Detection(
                index=detection.index,
                label=detection.label,
                confidence=detection.confidence,
                box=detection.box,
            )
            for detection in detections
        ]
        try:
            refined_detections = segmenter.segment(image, refined_detections)
        except Exception as exc:  # noqa: BLE001 - benchmark should explain setup issues
            raise RuntimeError(
                "SAM2 refinement failed. Make sure SAM2 weights and dependencies are available, "
                "or run detection validation without --refine."
            ) from exc
        warnings.extend(segmenter.pop_warnings())

        raw_predictions.append(
            [Prediction(d.label, d.confidence, d.box) for d in detections]
        )
        refined_predictions.append(
            [Prediction(d.label, d.confidence, d.box) for d in refined_detections]
        )
        raw_targets.append(item.targets)
        if number % 10 == 0 or number == len(items):
            LOGGER.info("Refinement benchmark: %d/%d images", number, len(items))

    baseline = mean_average_precision(raw_predictions, raw_targets)
    refined = mean_average_precision(refined_predictions, raw_targets)
    return {
        "method": "mask_refined_box_benchmark",
        "data": str(data_yaml),
        "split": split,
        "root": str(root),
        "images": len(items),
        "classes": {str(key): value for key, value in names.items()},
        "detector_weights": str(detector.weights),
        "sam_weights": str(segmentation_cfg.weights),
        "conf": conf,
        "iou": iou,
        "baseline": baseline,
        "refined": refined,
        "delta": {
            "map50": round(refined["map50"] - baseline["map50"], 4),
            "map50_95": round(refined["map50_95"] - baseline["map50_95"], 4),
        },
        "warnings": sorted(set(warnings)),
        "duration_seconds": round(time.perf_counter() - started, 2),
    }


def load_calorie_csv(
    csv_path: str | Path,
    images_dir: str | Path | None = None,
) -> dict[Path, list[dict[str, Any]]]:
    """Group a long-form calorie CSV by image.

    Required columns: image,label,grams. Optional: kcal,notes.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Calorie evaluation CSV not found: {path}")
    image_root = Path(images_dir) if images_dir else path.parent
    grouped: dict[Path, list[dict[str, Any]]] = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"image", "label", "grams"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Calorie CSV is missing columns: {', '.join(sorted(missing))}")
        for row_number, row in enumerate(reader, start=2):
            image_value = (row.get("image") or "").strip()
            label = (row.get("label") or "").strip()
            if not image_value or not label:
                raise ValueError(f"Empty image or label in calorie CSV row {row_number}")
            try:
                grams = float(row.get("grams") or "")
            except ValueError as exc:
                raise ValueError(f"Invalid grams in calorie CSV row {row_number}") from exc
            if grams <= 0:
                raise ValueError(f"Grams must be positive in calorie CSV row {row_number}")
            kcal_value = (row.get("kcal") or "").strip()
            kcal = float(kcal_value) if kcal_value else None
            image_path = Path(image_value)
            if not image_path.is_absolute():
                image_path = image_root / image_path
            grouped.setdefault(image_path, []).append(
                {
                    "label": label,
                    "grams": grams,
                    "kcal": kcal,
                    "notes": (row.get("notes") or "").strip(),
                }
            )
    if not grouped:
        raise ValueError(f"Calorie CSV has no rows: {path}")
    return grouped


def _label_matches(ground_truth: str, predicted_label: str, nutrition) -> bool:
    gt = slugify(ground_truth)
    pred = slugify(predicted_label)
    if gt == pred:
        return True
    record = nutrition.lookup(ground_truth)
    if record is not None and record.label == predicted_label:
        return True
    gt_tokens = set(gt.split("_"))
    pred_tokens = set(pred.split("_"))
    return bool(gt_tokens) and (gt_tokens <= pred_tokens or pred_tokens <= gt_tokens)


def calorie_benchmark(
    config: Config,
    csv_path: str | Path,
    images_dir: str | Path | None = None,
    use_gemini: bool = False,
    serving_scale: float = 1.0,
    limit: int | None = None,
) -> dict[str, Any]:
    """Score end-to-end calorie and portion estimates against labeled rows."""
    from .pipeline import FoodCaloriePipeline

    grouped = load_calorie_csv(csv_path, images_dir=images_dir)
    if limit is not None:
        grouped = dict(list(grouped.items())[: max(0, int(limit))])
    pipeline = FoodCaloriePipeline(config)
    nutrition = pipeline.nutrition

    per_image: list[dict[str, Any]] = []
    all_meal_abs_errors: list[float] = []
    all_meal_pct_errors: list[float] = []
    signed_errors: list[float] = []
    portion_abs_errors: list[float] = []
    portion_pct_errors: list[float] = []
    matched_items = 0
    total_items = 0
    count_errors: list[float] = []
    all_warnings: list[str] = []
    started = time.perf_counter()

    for number, (image_path, rows) in enumerate(grouped.items(), start=1):
        if not image_path.is_file():
            raise FileNotFoundError(f"Evaluation image not found: {image_path}")
        truth_items = []
        for row in rows:
            if row["kcal"] is not None:
                true_kcal = float(row["kcal"])
            else:
                record = nutrition.lookup(row["label"])
                if record is None:
                    raise ValueError(
                        f"No nutrition mapping for ground-truth label '{row['label']}' and no kcal column value"
                    )
                true_kcal = record.calories_for(row["grams"])
            truth_items.append({**row, "true_kcal": true_kcal})

        image = load_image(image_path)
        result = pipeline.analyze(
            image,
            use_gemini=use_gemini,
            serving_scale=serving_scale,
        )
        all_warnings.extend(result.warnings)
        true_total = sum(item["true_kcal"] for item in truth_items)
        predicted_total = result.total_calories
        abs_error = abs(predicted_total - true_total)
        pct_error = abs_error / max(true_total, 1.0) * 100.0
        all_meal_abs_errors.append(abs_error)
        all_meal_pct_errors.append(pct_error)
        signed_errors.append(predicted_total - true_total)
        count_errors.append(abs(len(result.items) - len(truth_items)))
        total_items += len(truth_items)

        used_predictions: set[int] = set()
        item_rows: list[dict[str, Any]] = []
        for truth in truth_items:
            best_index: int | None = None
            best_confidence = -1.0
            for index, prediction in enumerate(result.items):
                if index in used_predictions:
                    continue
                if _label_matches(truth["label"], prediction.label, nutrition):
                    if prediction.confidence > best_confidence:
                        best_confidence = prediction.confidence
                        best_index = index
            row_result: dict[str, Any] = {
                "label": truth["label"],
                "true_grams": truth["grams"],
                "true_kcal": round(truth["true_kcal"], 1),
                "matched": best_index is not None,
            }
            if best_index is not None:
                used_predictions.add(best_index)
                prediction = result.items[best_index]
                matched_items += 1
                portion_abs_errors.append(abs(prediction.grams - truth["grams"]))
                portion_pct_errors.append(abs(prediction.grams - truth["grams"]) / truth["grams"] * 100.0)
                row_result.update(
                    {
                        "predicted_grams": round(prediction.grams, 1),
                        "predicted_kcal": round(prediction.calories, 1),
                        "portion_method": prediction.portion_method,
                    }
                )
            item_rows.append(row_result)

        per_image.append(
            {
                "image": str(image_path),
                "true_kcal": round(true_total, 1),
                "predicted_kcal": round(predicted_total, 1),
                "abs_error_kcal": round(abs_error, 1),
                "pct_error": round(pct_error, 1),
                "items": item_rows,
                "warnings": result.warnings,
            }
        )
        if number % 5 == 0 or number == len(grouped):
            LOGGER.info("Calorie benchmark: %d/%d images", number, len(grouped))

    metrics = {
        "meal_mae_kcal": round(float(np.mean(all_meal_abs_errors)), 2),
        "meal_mape_pct": round(float(np.mean(all_meal_pct_errors)), 2),
        "meal_bias_kcal": round(float(np.mean(signed_errors)), 2),
        "portion_mae_g": round(float(np.mean(portion_abs_errors)), 2) if portion_abs_errors else None,
        "portion_mape_pct": round(float(np.mean(portion_pct_errors)), 2) if portion_pct_errors else None,
        "detection_recall": round(matched_items / max(total_items, 1), 4),
        "item_count_mae": round(float(np.mean(count_errors)), 2),
        "images": len(per_image),
        "ground_truth_items": total_items,
    }
    return {
        "method": "calorie_estimation_benchmark",
        "csv": str(csv_path),
        "gemini": bool(use_gemini),
        "serving_scale": serving_scale,
        "detector_weights": str(getattr(pipeline.detector, "weights", "unknown")),
        "metrics": metrics,
        "per_image": per_image,
        "warnings": sorted(set(all_warnings)),
        "duration_seconds": round(time.perf_counter() - started, 2),
    }


def metric_table(report: dict[str, Any]) -> str:
    """Small Markdown summary used by the CLI output and reports."""
    method = report.get("method")
    if method == "mask_refined_box_benchmark":
        baseline = report["baseline"]
        refined = report["refined"]
        delta = report["delta"]
        return "\n".join(
            [
                "| Metric | YOLOv8 boxes | + SAM2 refined | Delta |",
                "|---|---:|---:|---:|",
                f"| mAP@50 | {baseline['map50']:.4f} | {refined['map50']:.4f} | {delta['map50']:+.4f} |",
                f"| mAP@50-95 | {baseline['map50_95']:.4f} | {refined['map50_95']:.4f} | {delta['map50_95']:+.4f} |",
                f"| Predictions | {baseline['num_predictions']} | {refined['num_predictions']} | - |",
            ]
        )
    if method == "calorie_estimation_benchmark":
        metrics = report["metrics"]
        return "\n".join(
            [
                "| Metric | Value |",
                "|---|---:|",
                f"| Meal calorie MAE | {metrics['meal_mae_kcal']:.1f} kcal |",
                f"| Meal calorie MAPE | {metrics['meal_mape_pct']:.1f}% |",
                f"| Portion MAE | {metrics['portion_mae_g'] if metrics['portion_mae_g'] is not None else 'n/a'} g |",
                f"| Food detection recall | {metrics['detection_recall'] * 100:.1f}% |",
                f"| Images | {metrics['images']} |",
            ]
        )
    if method == "ultralytics_validation":
        metrics = report.get("metrics", {})
        return "\n".join(
            [
                "| Metric | Value |",
                "|---|---:|",
                f"| mAP@50 | {metrics.get('metrics/mAP50(B)', float('nan')):.4f} |",
                f"| mAP@50-95 | {metrics.get('metrics/mAP50-95(B)', float('nan')):.4f} |",
                f"| Precision | {metrics.get('metrics/precision(B)', float('nan')):.4f} |",
                f"| Recall | {metrics.get('metrics/recall(B)', float('nan')):.4f} |",
            ]
        )
    return ""
