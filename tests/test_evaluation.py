from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from PIL import Image

from foodcal.evaluation import load_calorie_csv, load_yolo_split, metric_table


def _make_dataset(tmp_path: Path) -> Path:
    root = tmp_path / "dataset"
    images = root / "images" / "val"
    labels = root / "labels" / "val"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    Image.new("RGB", (320, 240), (200, 200, 200)).save(images / "meal.jpg")
    (labels / "meal.txt").write_text("0 0.5 0.5 0.4 0.5\n", encoding="utf-8")
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": "dataset",
                "val": "images/val",
                "names": {0: "Pizza"},
            }
        ),
        encoding="utf-8",
    )
    return data_yaml


def test_load_yolo_split(tmp_path):
    data_yaml = _make_dataset(tmp_path)
    items, names, root = load_yolo_split(data_yaml, split="val")
    assert len(items) == 1
    assert names[0] == "Pizza"
    target = items[0].targets[0]
    assert target.label == "pizza"
    assert target.box.width == pytest.approx(128.0)
    assert target.box.height == pytest.approx(120.0)
    assert root.name == "dataset"


def test_limit_yolo_split(tmp_path):
    data_yaml = _make_dataset(tmp_path)
    items, _, _ = load_yolo_split(data_yaml, split="val", limit=1)
    assert len(items) == 1


def test_calorie_csv_grouping(tmp_path):
    csv_path = tmp_path / "eval.csv"
    csv_path.write_text(
        "image,label,grams,kcal\nmeal.jpg,pizza,200,530\nmeal.jpg,banana,120,\n",
        encoding="utf-8",
    )
    grouped = load_calorie_csv(csv_path)
    rows = next(iter(grouped.values()))
    assert len(rows) == 2
    assert rows[0]["kcal"] == 530.0
    assert rows[1]["kcal"] is None


def test_calorie_csv_requires_columns(tmp_path):
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text("image,label\nmeal.jpg,pizza\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_calorie_csv(csv_path)


def test_metric_table_refine():
    report = {
        "method": "mask_refined_box_benchmark",
        "baseline": {"map50": 0.746, "map50_95": 0.5, "num_predictions": 10},
        "refined": {"map50": 0.81, "map50_95": 0.54, "num_predictions": 10},
        "delta": {"map50": 0.064, "map50_95": 0.04},
    }
    table = metric_table(report)
    assert "0.7460" in table
    assert "0.8100" in table
