"""Local nutrition lookup with sensible alias handling.

The CSV is intentionally small and editable. It is not a substitute for a
validated food-composition database, but it makes the pipeline fully
reproducible and easy to understand.
"""

from __future__ import annotations

import csv
import logging
import re
from pathlib import Path
from typing import Iterable

from .config import NutritionConfig, resolve_path
from .models import FoodRecord
from .utils import slugify

LOGGER = logging.getLogger(__name__)

GENERIC_FOOD = FoodRecord(
    label="unknown_food",
    display_name="Unknown food",
    aliases=(),
    kcal_per_100g=150.0,
    protein_g=6.0,
    carbs_g=20.0,
    fat_g=5.0,
    fiber_g=2.0,
    typical_serving_g=150.0,
    is_generic=True,
)

_SPLIT = re.compile(r"[^a-z0-9]+")


def _normalize(text: str) -> str:
    return " ".join(part for part in _SPLIT.split(str(text).lower()) if part)


class NutritionDB:
    """Fast lookup from detector labels / aliases to per-100-g nutrition."""

    def __init__(self, config: NutritionConfig | None = None, csv_path: str | Path | None = None):
        self.config = config or NutritionConfig()
        path = Path(csv_path) if csv_path is not None else resolve_path(self.config.csv)
        self.path = path
        self.records: dict[str, FoodRecord] = {}
        self._index: dict[str, str] = {}
        self._load(path)

    def _load(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"Nutrition database not found: {path}")
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            required = {
                "label",
                "display_name",
                "aliases",
                "kcal_per_100g",
                "protein_g",
                "carbs_g",
                "fat_g",
                "fiber_g",
                "typical_serving_g",
            }
            missing = required - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"Nutrition CSV is missing columns: {', '.join(sorted(missing))}")
            for row_number, row in enumerate(reader, start=2):
                try:
                    label = slugify(row["label"])
                    aliases = tuple(
                        alias.strip()
                        for alias in (row.get("aliases") or "").split("|")
                        if alias.strip()
                    )
                    record = FoodRecord(
                        label=label,
                        display_name=(row.get("display_name") or label).strip(),
                        aliases=aliases,
                        kcal_per_100g=float(row["kcal_per_100g"]),
                        protein_g=float(row["protein_g"]),
                        carbs_g=float(row["carbs_g"]),
                        fat_g=float(row["fat_g"]),
                        fiber_g=float(row["fiber_g"]),
                        typical_serving_g=float(row["typical_serving_g"]),
                    )
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid numeric value in nutrition CSV row {row_number}: {exc}") from exc
                if label in self.records:
                    raise ValueError(f"Duplicate nutrition label: {label}")
                self.records[label] = record
                for alias in (label, *aliases, record.display_name):
                    self._index[_normalize(alias)] = label

        if not self.records:
            raise ValueError(f"Nutrition database is empty: {path}")

    @property
    def labels(self) -> list[str]:
        return list(self.records)

    def lookup(self, label: str) -> FoodRecord | None:
        """Look up a label; returns None when no safe mapping exists."""
        key = _normalize(label)
        if not key:
            return None
        if key in self._index:
            return self.records[self._index[key]]
        if key.endswith("ies") and f"{key[:-3]}y" in self._index:
            return self.records[self._index[f"{key[:-3]}y"]]
        if key.endswith("s") and key[:-1] in self._index:
            return self.records[self._index[key[:-1]]]
        if key.endswith("es") and key[:-2] in self._index:
            return self.records[self._index[key[:-2]]]

        # A detector label may contain a known alias, so
        # "slice of pizza" -> "pizza" and
        # "grilled chicken breast" -> "chicken breast".
        #
        # The reverse direction is deliberately not allowed: a single generic
        # word must not match a longer alias. Otherwise a COCO "bowl" detection
        # would match the rice alias "bowl of rice" and every curry served in a
        # bowl would be reported as white rice.
        tokens = set(key.split())
        candidates: list[tuple[int, str]] = []
        for alias, canonical in self._index.items():
            alias_tokens = set(alias.split())
            if not alias_tokens:
                continue
            if alias_tokens <= tokens:
                candidates.append((len(alias_tokens), canonical))
        if candidates:
            candidates.sort(reverse=True)
            return self.records[candidates[0][1]]
        return None

    def require(self, label: str) -> FoodRecord:
        record = self.lookup(label)
        if record is None:
            raise KeyError(f"No nutrition entry found for '{label}'")
        return record

    def resolve(self, label: str) -> FoodRecord | None:
        """Return a generic record for unknown labels when configured."""
        record = self.lookup(label)
        if record is not None:
            return record
        if self.config.include_unknown:
            return GENERIC_FOOD
        return None

    def calories_for(self, label: str, grams: float) -> float:
        return self.require(label).calories_for(grams)

    @staticmethod
    def aliases_for(record: FoodRecord) -> Iterable[str]:
        return (record.label, record.display_name, *record.aliases)
