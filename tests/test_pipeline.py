from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from foodcal.config import Config, DetectorConfig, NutritionConfig
from foodcal.models import Box, Detection, GeminiPortion
from foodcal.nutrition import GENERIC_FOOD, NutritionDB
from foodcal.pipeline import FoodCaloriePipeline


@pytest.fixture()
def nutrition() -> NutritionDB:
    return NutritionDB(NutritionConfig())


@pytest.fixture()
def image() -> Image.Image:
    return Image.new("RGB", (200, 200), (240, 235, 225))


class FakeDetector:
    backend = "yolov8"
    weights = "fake.pt"
    used_fallback = False

    def __init__(self):
        self.warnings = []
        self.calls = 0

    def detect(self, image):
        self.calls += 1
        return [
            Detection(1, "pizza", 0.90, Box(20, 20, 180, 120)),
            Detection(2, "person", 0.97, Box(0, 0, 10, 10)),
        ]


class FakeSegmenter:
    backend = "sam2"

    def __init__(self):
        self.warnings = []

    def segment(self, image, detections):
        for detection in detections:
            mask = np.zeros((image.height, image.width), dtype=bool)
            box = detection.box
            mask[int(box.y1) : int(box.y2), int(box.x1) : int(box.x2)] = True
            detection.mask = mask
            detection.segmenter = "sam2"
        return detections

    def pop_warnings(self):
        return []


class FakeGemini:
    available = True

    def __init__(self, grams=150.0, confidence=0.80, food_label=""):
        self.grams = grams
        self.confidence = confidence
        self.food_label = food_label
        self.calls = 0

    def estimate(self, annotated_image, detections, label_choices=None):
        self.calls += 1
        assert label_choices is None or "white rice" in label_choices
        assert len(detections) == 1
        return {
            detections[0].index: GeminiPortion(
                self.grams,
                self.confidence,
                "looks like a personal pizza",
                food_label=self.food_label,
            )
        }


def make_pipeline(nutrition: NutritionDB, gemini=None) -> FoodCaloriePipeline:
    config = Config(detector=DetectorConfig(weights="fake.pt"))
    return FoodCaloriePipeline(
        config,
        detector=FakeDetector(),
        segmenter=FakeSegmenter(),
        gemini=gemini if gemini is not None else FakeGemini(),
        nutrition=nutrition,
    )


def test_pipeline_end_to_end_filters_non_food(nutrition, image):
    pipeline = make_pipeline(nutrition)
    result = pipeline.analyze(image, use_gemini=True)
    assert len(result.items) == 1
    item = result.items[0]
    assert item.label == "pizza"
    assert item.grams == pytest.approx(160.0)  # 0.8 * 150 + 0.2 * 200
    assert item.calories == pytest.approx(425.6)
    assert item.portion_method == "gemini+prior"
    assert item.detected_label == "pizza"
    assert item.to_dict()["detected_label"] == "pizza"
    assert result.meta["segmentation"] == "sam2"
    assert result.meta["gemini_used"] is True
    assert any("Ignored detections" in warning for warning in result.warnings)
    assert result.image_width == 200


def test_gemini_label_refines_detector_label(nutrition, image):
    pipeline = make_pipeline(nutrition, gemini=FakeGemini(food_label="white rice"))

    class RiceDetector(FakeDetector):
        def detect(self, image):
            return [Detection(1, "fried_rice", 0.90, Box(20, 20, 180, 120))]

    pipeline.detector = RiceDetector()
    result = pipeline.analyze(image, use_gemini=True)
    item = result.items[0]
    assert item.label == "white_rice"
    assert item.display_name == "White rice"
    assert item.detected_label == "fried_rice"
    assert item.label_source == "gemini"
    assert "checked by Gemini" in item.notes
    assert result.meta["gemini_label_refinements"]["#1"] == {
        "detector": "fried_rice",
        "gemini": "white_rice",
    }


def test_gemini_unknown_label_keeps_detector_label(nutrition, image):
    pipeline = make_pipeline(nutrition, gemini=FakeGemini(food_label="mystery stew"))

    class RiceDetector(FakeDetector):
        def detect(self, image):
            return [Detection(1, "fried_rice", 0.90, Box(20, 20, 180, 120))]

    pipeline.detector = RiceDetector()
    result = pipeline.analyze(image, use_gemini=True)
    item = result.items[0]
    assert item.label == "fried_rice"
    assert item.detected_label == "fried_rice"
    assert item.label_source == "detector"
    assert "gemini_label_refinements" not in result.meta


def test_generic_food_proposal_is_named_by_gemini(nutrition, image):
    pipeline = make_pipeline(nutrition, gemini=FakeGemini(food_label="chicken curry"))

    class ProposalDetector(FakeDetector):
        def detect(self, image):
            return [Detection(1, "food", 0.80, Box(20, 20, 180, 120))]

    pipeline.detector = ProposalDetector()
    result = pipeline.analyze(image, use_gemini=True)
    assert len(result.items) == 1
    item = result.items[0]
    assert item.label == "chicken_curry"
    assert item.detected_label == "food"
    assert item.label_source == "gemini"
    assert result.meta["gemini_label_refinements"]["#1"] == {
        "detector": "food",
        "gemini": "chicken_curry",
    }


def test_unmapped_generic_food_proposal_is_dropped(nutrition, image):
    pipeline = make_pipeline(nutrition, gemini=FakeGemini(food_label="mystery stew"))

    class ProposalDetector(FakeDetector):
        def detect(self, image):
            return [Detection(1, "food", 0.80, Box(20, 20, 180, 120))]

    pipeline.detector = ProposalDetector()
    result = pipeline.analyze(image, use_gemini=True)
    assert result.items == []
    assert any("could not map generic food region" in warning for warning in result.warnings)
    assert any("No mapped food remained" in warning for warning in result.warnings)


def test_generic_food_proposal_requires_gemini(nutrition, image):
    pipeline = make_pipeline(nutrition)

    class ProposalDetector(FakeDetector):
        def detect(self, image):
            return [Detection(1, "food", 0.80, Box(20, 20, 180, 120))]

    pipeline.detector = ProposalDetector()
    result = pipeline.analyze(image, use_gemini=False)
    assert result.items == []
    assert any("generic food region" in warning for warning in result.warnings)
    assert any("Gemini is off" in warning for warning in result.warnings)


def test_pipeline_uses_prior_without_gemini(nutrition, image):
    pipeline = make_pipeline(nutrition)
    result = pipeline.analyze(image, use_gemini=False)
    item = result.items[0]
    assert item.grams == pytest.approx(200.0)
    assert item.calories == pytest.approx(532.0)
    assert item.portion_method == "serving_prior"
    assert not any("No image-specific portion" in warning for warning in result.warnings)


def test_pipeline_no_detections(nutrition, image):
    pipeline = make_pipeline(nutrition)

    class EmptyDetector(FakeDetector):
        def detect(self, image):
            return []

    pipeline.detector = EmptyDetector()
    result = pipeline.analyze(image)
    assert result.items == []
    assert result.total_calories == 0
    assert any("No mapped food detected" in warning for warning in result.warnings)


def test_pipeline_ignores_container_labels_but_keeps_food(nutrition, image):
    pipeline = make_pipeline(nutrition)

    class BowlAndPizzaDetector(FakeDetector):
        def detect(self, image):
            return [
                Detection(1, "bowl", 0.94, Box(10, 10, 190, 190)),
                Detection(2, "dining_table", 0.88, Box(0, 0, 200, 200)),
                Detection(3, "pizza", 0.90, Box(20, 20, 180, 120)),
            ]

    pipeline.detector = BowlAndPizzaDetector()
    result = pipeline.analyze(image, use_gemini=False)
    assert [item.label for item in result.items] == ["pizza"]
    assert result.meta["ignored_non_food"] == ["bowl", "dining_table"]
    assert any("container/tableware" in warning for warning in result.warnings)


def test_bowl_only_is_not_reported_as_rice(nutrition, image):
    pipeline = make_pipeline(nutrition)

    class BowlDetector(FakeDetector):
        used_fallback = True
        fallback_message = "COCO fallback is active."

        def detect(self, image):
            return [Detection(1, "bowl", 0.94, Box(10, 10, 190, 190))]

    pipeline.detector = BowlDetector()
    result = pipeline.analyze(image, use_gemini=False)
    assert result.items == []
    assert result.total_calories == 0
    assert result.meta["ignored_non_food"] == ["bowl"]
    assert any("container/tableware" in warning for warning in result.warnings)
    assert any("cannot recognize curry, rice, or dal" in warning for warning in result.warnings)


def test_generic_food_when_unknown_allowed(nutrition, image):
    pipeline = make_pipeline(nutrition)
    pipeline.nutrition = NutritionDB(NutritionConfig(include_unknown=True))
    pipeline.detector = FakeDetector()
    result = pipeline.analyze(image, use_gemini=False)
    by_label = {item.label for item in result.items}
    assert "unknown_food" in by_label
    generic_item = next(item for item in result.items if item.label == "unknown_food")
    assert generic_item.nutrition_source == "generic"
    assert "Generic" in generic_item.notes or "generic" in generic_item.notes
    assert GENERIC_FOOD.is_generic


def test_fallback_warning_repeats_for_reused_pipeline(nutrition, image):
    pipeline = make_pipeline(nutrition)

    class FallbackDetector(FakeDetector):
        used_fallback = True
        fallback_message = "Fallback weights are active."

    pipeline.detector = FallbackDetector()
    first = pipeline.analyze(image, use_gemini=False)
    second = pipeline.analyze(image, use_gemini=False)
    assert any("Fallback weights" in warning for warning in first.warnings)
    assert any("Fallback weights" in warning for warning in second.warnings)


def test_serving_scale(nutrition, image):
    pipeline = make_pipeline(nutrition)
    result = pipeline.analyze(image, use_gemini=False, serving_scale=1.5)
    assert result.items[0].grams == pytest.approx(300.0)
    assert "scaled" in result.items[0].notes


def test_invalid_serving_scale(nutrition, image):
    pipeline = make_pipeline(nutrition)
    with pytest.raises(ValueError):
        pipeline.analyze(image, serving_scale=0)
