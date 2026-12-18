"""FoodLens AI: detection-driven, portion-aware calorie estimation."""

from .config import Config, load_config
from .pipeline import FoodCaloriePipeline
from .models import Box, Detection, FoodItem, MealResult

__all__ = [
    "Box",
    "Config",
    "Detection",
    "FoodCaloriePipeline",
    "FoodItem",
    "MealResult",
    "load_config",
]

__version__ = "1.0.0"
