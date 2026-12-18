"""Small, dependency-light data structures shared by the whole pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Box:
    """Axis-aligned box in pixel coordinates: (x1, y1, x2, y2)."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def as_list(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]

    def clip(self, width: int, height: int) -> "Box":
        return Box(
            x1=float(np.clip(self.x1, 0, width)),
            y1=float(np.clip(self.y1, 0, height)),
            x2=float(np.clip(self.x2, 0, width)),
            y2=float(np.clip(self.y2, 0, height)),
        )

    def iou(self, other: "Box") -> float:
        inter_x1 = max(self.x1, other.x1)
        inter_y1 = max(self.y1, other.y1)
        inter_x2 = min(self.x2, other.x2)
        inter_y2 = min(self.y2, other.y2)
        inter = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def to_dict(self) -> dict[str, float]:
        return {"x1": self.x1, "y1": self.y1, "x2": self.x2, "y2": self.y2}


@dataclass
class Detection:
    """One food detection. `index` is 1-based and used in Gemini prompts."""

    index: int
    label: str
    confidence: float
    box: Box
    mask: np.ndarray | None = field(default=None, repr=False)
    mask_confidence: float = 1.0
    segmenter: str = "none"

    @property
    def mask_area(self) -> int:
        if self.mask is None:
            return 0
        return int(np.count_nonzero(self.mask))

    @property
    def mask_box(self) -> Box | None:
        if self.mask is None or not self.mask.any():
            return None
        rows, cols = np.where(self.mask)
        return Box(float(cols.min()), float(rows.min()), float(cols.max() + 1), float(rows.max() + 1))

    @property
    def mask_fill(self) -> float:
        """Fraction of the detection box occupied by the mask."""
        if self.box.area <= 0 or self.mask is None:
            return 1.0
        return float(np.clip(self.mask_area / self.box.area, 0.0, 1.0))


@dataclass(frozen=True)
class FoodRecord:
    """Nutrition values per 100 g plus a standard serving prior."""

    label: str
    display_name: str
    aliases: tuple[str, ...]
    kcal_per_100g: float
    protein_g: float
    carbs_g: float
    fat_g: float
    fiber_g: float
    typical_serving_g: float
    is_generic: bool = False

    def calories_for(self, grams: float) -> float:
        return self.kcal_per_100g * grams / 100.0

    def macros_for(self, grams: float) -> dict[str, float]:
        factor = grams / 100.0
        return {
            "protein_g": self.protein_g * factor,
            "carbs_g": self.carbs_g * factor,
            "fat_g": self.fat_g * factor,
            "fiber_g": self.fiber_g * factor,
        }


@dataclass(frozen=True)
class GeminiPortion:
    """A VLM's absolute portion estimate and optional food label for one detection."""

    grams: float
    confidence: float
    notes: str = ""
    food_label: str = ""


@dataclass
class FoodItem:
    """One estimated food item in a meal."""

    label: str
    display_name: str
    grams: float
    calories: float
    protein_g: float
    carbs_g: float
    fat_g: float
    fiber_g: float
    detection_confidence: float
    portion_confidence: float
    portion_method: str
    box: Box | None = None
    mask: np.ndarray | None = field(default=None, repr=False)
    notes: str = ""
    nutrition_source: str = "local"
    detected_label: str = ""
    label_source: str = "detector"

    @property
    def confidence(self) -> float:
        """Conservative end-to-end confidence for this item."""
        return float(np.clip(self.detection_confidence * self.portion_confidence, 0.0, 1.0))

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "display_name": self.display_name,
            "grams": round(self.grams, 1),
            "calories": round(self.calories, 1),
            "protein_g": round(self.protein_g, 1),
            "carbs_g": round(self.carbs_g, 1),
            "fat_g": round(self.fat_g, 1),
            "fiber_g": round(self.fiber_g, 1),
            "detection_confidence": round(self.detection_confidence, 3),
            "portion_confidence": round(self.portion_confidence, 3),
            "confidence": round(self.confidence, 3),
            "portion_method": self.portion_method,
            "box": self.box.to_dict() if self.box else None,
            "notes": self.notes,
            "nutrition_source": self.nutrition_source,
            "detected_label": self.detected_label or self.label,
            "label_source": self.label_source,
        }


@dataclass
class MealResult:
    """Everything needed to display, save, or evaluate one meal prediction."""

    image_width: int
    image_height: int
    items: list[FoodItem] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def total_calories(self) -> float:
        return sum(item.calories for item in self.items)

    @property
    def total_protein_g(self) -> float:
        return sum(item.protein_g for item in self.items)

    @property
    def total_carbs_g(self) -> float:
        return sum(item.carbs_g for item in self.items)

    @property
    def total_fat_g(self) -> float:
        return sum(item.fat_g for item in self.items)

    @property
    def total_fiber_g(self) -> float:
        return sum(item.fiber_g for item in self.items)

    @property
    def total_grams(self) -> float:
        return sum(item.grams for item in self.items)

    @property
    def confidence(self) -> float:
        if not self.items:
            return 0.0
        return float(np.mean([item.confidence for item in self.items]))

    def summary(self) -> dict[str, float]:
        return {
            "calories": round(self.total_calories, 1),
            "protein_g": round(self.total_protein_g, 1),
            "carbs_g": round(self.total_carbs_g, 1),
            "fat_g": round(self.total_fat_g, 1),
            "fiber_g": round(self.total_fiber_g, 1),
            "grams": round(self.total_grams, 1),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "totals": self.summary(),
            "items": [item.to_dict() for item in self.items],
            "warnings": list(self.warnings),
            "meta": dict(self.meta),
            "timings_seconds": {key: round(value, 3) for key, value in self.timings.items()},
            "image": {"width": self.image_width, "height": self.image_height},
            "confidence": round(self.confidence, 3),
            "disclaimer": (
                "Estimated from a single image. Portion size and calories are approximate "
                "and are not medical or dietary advice."
            ),
        }
