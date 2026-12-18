from __future__ import annotations

import pytest

from foodcal.config import GeminiConfig, NutritionConfig
from foodcal.models import Box, Detection, GeminiPortion
from foodcal.nutrition import NutritionDB
from foodcal.portion import PortionEstimator


@pytest.fixture()
def db() -> NutritionDB:
    return NutritionDB(NutritionConfig())


@pytest.fixture()
def detector() -> Detection:
    return Detection(1, "pizza", 0.9, Box(0, 0, 100, 100))


def test_gemini_is_blended_with_prior(db, detector):
    portion = PortionEstimator(GeminiConfig(gemini_weight=0.8)).estimate(
        db.require("pizza"), detector, GeminiPortion(150, 0.9, "small")
    )
    assert portion.grams == pytest.approx(160.0)
    assert portion.method == "gemini+prior"
    assert "small" in portion.notes


def test_low_confidence_gemini_uses_prior(db, detector):
    portion = PortionEstimator(GeminiConfig(min_confidence=0.35)).estimate(
        db.require("pizza"), detector, GeminiPortion(800, 0.1)
    )
    assert portion.grams == db.require("pizza").typical_serving_g
    assert portion.method == "serving_prior"
    assert "below" in portion.notes


def test_gemini_grams_are_bounded(db, detector):
    high = PortionEstimator(GeminiConfig()).estimate(
        db.require("pizza"), detector, GeminiPortion(5000, 1.0)
    )
    low = PortionEstimator(GeminiConfig()).estimate(
        db.require("pizza"), detector, GeminiPortion(1, 1.0)
    )
    assert high.grams <= db.require("pizza").typical_serving_g * 4.0
    assert low.grams >= 1.0
    assert high.grams > low.grams


def test_generic_record_lowers_confidence():
    db = NutritionDB(NutritionConfig(include_unknown=True))
    generic = db.resolve("mystery")
    portion = PortionEstimator().estimate(generic, Detection(1, "mystery", 0.8, Box(0, 0, 10, 10)))
    assert portion.confidence <= 0.30


def test_mask_adds_small_confidence_bonus(db):
    no_mask = PortionEstimator().estimate(
        db.require("pizza"), Detection(1, "pizza", 0.7, Box(0, 0, 100, 100))
    )
    import numpy as np

    mask = np.zeros((100, 100), dtype=bool)
    mask[10:90, 10:90] = True
    with_mask = PortionEstimator().estimate(
        db.require("pizza"),
        Detection(1, "pizza", 0.7, Box(0, 0, 100, 100), mask=mask),
    )
    assert with_mask.confidence > no_mask.confidence
