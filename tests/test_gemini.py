from __future__ import annotations

import pytest

from foodcal.gemini import GeminiError, GeminiPortionEstimator
from foodcal.models import Box, Detection


def test_parse_valid_items():
    payload = {
        "items": [
            {
                "id": 1,
                "food_label": "white rice",
                "estimated_grams": 220,
                "confidence": 0.8,
                "notes": "large slice",
            },
            {"id": 2, "food_label": "chicken curry", "estimated_grams": 80, "confidence": 0.6},
        ]
    }
    parsed = GeminiPortionEstimator.parse_items(payload, {1, 2})
    assert parsed[1].grams == 220
    assert parsed[1].food_label == "white_rice"
    assert parsed[2].confidence == 0.6
    assert parsed[2].food_label == "chicken_curry"


def test_ignores_invalid_ids_and_implausible_weights():
    payload = {
        "items": [
            {"id": 99, "estimated_grams": 100, "confidence": 0.9},
            {"id": 1, "estimated_grams": 0, "confidence": 0.9},
            {"id": 2, "estimated_grams": 50, "confidence": 0.9},
        ]
    }
    parsed = GeminiPortionEstimator.parse_items(payload, {1, 2})
    assert set(parsed) == {2}


def test_clamps_confidence():
    payload = {"items": [{"id": 1, "estimated_grams": 90, "confidence": 3.5}]}
    parsed = GeminiPortionEstimator.parse_items(payload, {1})
    assert parsed[1].confidence == 1.0


def test_no_valid_items_raises():
    with pytest.raises(GeminiError):
        GeminiPortionEstimator.parse_items({"items": []}, {1})


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    estimator = GeminiPortionEstimator()
    assert estimator.available is False
    detection = Detection(1, "pizza", 0.9, Box(0, 0, 10, 10))
    with pytest.raises(GeminiError):
        estimator.estimate("not-used.jpg", [detection])


def test_availability(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    estimator = GeminiPortionEstimator()
    assert estimator.available is True
