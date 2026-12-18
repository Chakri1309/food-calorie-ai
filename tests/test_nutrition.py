from __future__ import annotations

import pytest

from foodcal.config import NutritionConfig
from foodcal.nutrition import GENERIC_FOOD, NutritionDB


@pytest.fixture()
def db() -> NutritionDB:
    return NutritionDB(NutritionConfig())


@pytest.mark.parametrize(
    "label,expected",
    [
        ("pizza", "pizza"),
        ("hot dog", "hot_dog"),
        ("hot_dog", "hot_dog"),
        ("pizza slice", "pizza"),
        ("slice of pizza", "pizza"),
        ("fries", "french_fries"),
        ("steamed rice", "white_rice"),
        ("dahi", "curd"),
        ("chicken biryani", "biryani"),
        ("Grilled Chicken Breast", "grilled_chicken"),
    ],
)
def test_alias_lookup(db, label, expected):
    record = db.lookup(label)
    assert record is not None
    assert record.label == expected


@pytest.mark.parametrize("label", ["bowl", "cup", "plate", "dining table"])
def test_container_labels_do_not_match_longer_food_aliases(db, label):
    # Regression: a COCO "bowl" detection used to fuzzy-match "bowl of rice",
    # so curry served in a bowl was reported as white rice.
    assert db.lookup(label) is None


def test_explicit_rice_phrase_still_matches(db):
    record = db.lookup("bowl of rice")
    assert record is not None
    assert record.label == "white_rice"


def test_calories_for(db):
    pizza = db.require("pizza")
    assert pizza.calories_for(200) == pytest.approx(532.0)
    macros = pizza.macros_for(200)
    assert macros["protein_g"] == pytest.approx(22.0)
    assert macros["carbs_g"] == pytest.approx(66.0)


def test_unknown_returns_none_by_default(db):
    assert db.lookup("dragon fruit") is None
    assert db.resolve("dragon fruit") is None


def test_unknown_can_return_generic():
    db = NutritionDB(NutritionConfig(include_unknown=True))
    record = db.resolve("mystery stew")
    assert record is GENERIC_FOOD
    assert record.is_generic
    assert record.label == "unknown_food"


def test_database_has_expected_columns_and_unique_labels(db):
    assert len(db.records) >= 40
    assert db.records["pizza"].display_name == "Pizza"
    assert all(record.typical_serving_g > 0 for record in db.records.values())
