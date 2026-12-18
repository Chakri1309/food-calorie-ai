from __future__ import annotations

from pathlib import Path

from foodcal.config import DetectorConfig
from foodcal.detector import YoloDetector, deduplicate_detections
from foodcal.models import Box, Detection


def test_open_vocab_fallback_when_custom_weights_missing(tmp_path: Path):
    missing = tmp_path / "missing_food.pt"
    config = DetectorConfig(
        weights=str(missing),
        open_vocab=True,
        open_vocab_weights="yolov8s-worldv2.pt",
    )
    detector = YoloDetector(config, prompts=["white rice", "curry"])
    assert detector.mode == "open_vocab"
    assert detector.backend == "yolov8-world"
    assert detector.used_fallback is True
    assert detector.weights.endswith("yolov8s-worldv2.pt")
    assert "Zero-shot labels are approximate" in detector.fallback_message


def test_coco_fallback_when_open_vocab_disabled(tmp_path: Path):
    missing = tmp_path / "missing_food.pt"
    config = DetectorConfig(
        weights=str(missing),
        open_vocab=False,
        fallback_weights="yolov8s.pt",
    )
    detector = YoloDetector(config, prompts=["white rice"])
    assert detector.mode == "coco"
    assert detector.backend == "yolov8"
    assert detector.used_fallback is True
    assert detector.weights.endswith("yolov8s.pt")


def test_custom_weights_disable_fallback(tmp_path: Path):
    weights = tmp_path / "food.pt"
    weights.write_bytes(b"not a real checkpoint; only path resolution is tested")
    config = DetectorConfig(weights=str(weights), open_vocab=True)
    detector = YoloDetector(config, prompts=["white rice"])
    assert detector.mode == "custom"
    assert detector.used_fallback is False
    assert detector.fallback_message is None
    assert detector.weights == str(weights)


def _detection(label: str, confidence: float, box: Box) -> Detection:
    return Detection(index=1, label=label, confidence=confidence, box=box)


def test_deduplicate_drops_same_label_containment():
    larger = _detection("fried_rice", 0.90, Box(0, 0, 100, 100))
    nested = _detection("fried_rice", 0.60, Box(5, 5, 95, 95))
    kept = deduplicate_detections([nested, larger])
    assert kept == [larger]


def test_deduplicate_keeps_different_labels():
    rice = _detection("white_rice", 0.90, Box(0, 0, 100, 100))
    curry = _detection("chicken_curry", 0.60, Box(10, 10, 80, 80))
    kept = deduplicate_detections([curry, rice])
    assert rice in kept
    assert curry in kept


def test_deduplicate_keeps_separate_servings():
    left = _detection("white_rice", 0.90, Box(0, 0, 60, 100))
    right = _detection("white_rice", 0.88, Box(55, 0, 120, 100))
    kept = deduplicate_detections([left, right])
    assert kept == [left, right]
