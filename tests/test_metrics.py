from __future__ import annotations

import pytest

from foodcal.metrics import Prediction, Target, mean_average_precision
from foodcal.models import Box


def test_perfect_predictions_score_one():
    target = Target("pizza", Box(0, 0, 100, 100))
    pred = Prediction("pizza", 0.9, Box(0, 0, 100, 100))
    metrics = mean_average_precision([[pred]], [[target]])
    assert metrics["map50"] == pytest.approx(1.0)
    assert metrics["map50_95"] == pytest.approx(1.0)
    assert metrics["num_targets"] == 1


def test_half_iou_scores_map50_but_not_map75():
    target = Target("pizza", Box(0, 0, 100, 100))
    pred = Prediction("pizza", 0.9, Box(0, 0, 50, 100))
    metrics = mean_average_precision([[pred]], [[target]])
    assert metrics["map50"] == pytest.approx(1.0)
    assert metrics["map50_95"] < 1.0


def test_false_positive_lowers_ap():
    target = Target("pizza", Box(0, 0, 100, 100))
    preds = [
        Prediction("pizza", 0.99, Box(300, 300, 350, 350)),
        Prediction("pizza", 0.90, Box(0, 0, 100, 100)),
    ]
    metrics = mean_average_precision([[pred for pred in preds]], [[target]])
    assert metrics["map50"] == pytest.approx(0.5)


def test_missing_detection_scores_zero():
    target = Target("pizza", Box(0, 0, 100, 100))
    metrics = mean_average_precision([[]], [[target]])
    assert metrics["map50"] == pytest.approx(0.0)
    assert metrics["map50_95"] == pytest.approx(0.0)


def test_requires_matching_image_counts():
    with pytest.raises(ValueError):
        mean_average_precision([], [[Target("pizza", Box(0, 0, 1, 1))]])


def test_no_targets_raises():
    with pytest.raises(ValueError):
        mean_average_precision([[]], [[]])


def test_box_iou_edges():
    box = Box(10, 20, 50, 60)
    assert box.area == 1600
    assert box.iou(box) == pytest.approx(1.0)
    assert box.iou(Box(60, 80, 90, 100)) == pytest.approx(0.0)
    assert box.center == (30.0, 40.0)
    clipped = Box(-10, -10, 500, 500).clip(100, 80)
    assert clipped.as_list() == [0.0, 0.0, 100.0, 80.0]
