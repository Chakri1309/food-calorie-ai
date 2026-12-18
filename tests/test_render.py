from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from foodcal.models import Box, Detection, FoodItem, MealResult
from foodcal.render import draw_prompt_image, render_result, save_image


@pytest.fixture()
def image(tmp_path: Path) -> Path:
    path = tmp_path / "meal.jpg"
    Image.new("RGB", (400, 300), (235, 230, 220)).save(path)
    return path


def test_render_prompt_image(image):
    mask = np.zeros((300, 400), dtype=bool)
    mask[50:150, 30:250] = True
    detection = Detection(1, "pizza", 0.9, Box(30, 50, 250, 150), mask=mask)
    rendered = draw_prompt_image(image, [detection])
    assert rendered.size == (400, 300)
    assert rendered.mode == "RGB"


def test_render_result_with_items(image, tmp_path):
    mask = np.zeros((300, 400), dtype=bool)
    mask[50:150, 30:250] = True
    item = FoodItem(
        label="pizza",
        display_name="Pizza",
        grams=200,
        calories=532,
        protein_g=22,
        carbs_g=66,
        fat_g=20,
        fiber_g=4.6,
        detection_confidence=0.9,
        portion_confidence=0.8,
        portion_method="gemini+prior",
        box=Box(30, 50, 250, 150),
        mask=mask,
    )
    result = MealResult(
        image_width=400,
        image_height=300,
        items=[item],
        meta={"segmentation": "sam2", "gemini_used": True},
    )
    rendered = render_result(image, result)
    assert rendered.size == (400, 300)
    output = save_image(rendered, tmp_path / "out.jpg")
    assert output.is_file()
    assert output.stat().st_size > 1000


def test_render_empty_result(image):
    result = MealResult(image_width=400, image_height=300)
    rendered = render_result(image, result)
    assert rendered.size == (400, 300)
    assert rendered.mode == "RGB"
