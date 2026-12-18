"""Configuration loading with small, readable dataclasses."""

from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGGER = logging.getLogger(__name__)


class ConfigError(ValueError):
    """Raised when a configuration file is invalid."""


@dataclass
class DetectorConfig:
    weights: str = "weights/food_yolov8.pt"
    fallback_weights: str = "yolov8s.pt"
    # When the fine-tuned detector is missing, YOLO-World can propose food
    # regions from the nutrition labels without training. Its labels are
    # zero-shot approximations, so Gemini verifies them when enabled.
    open_vocab: bool = True
    open_vocab_weights: str = "yolov8s-worldv2.pt"
    open_vocab_prompts: list[str] = field(default_factory=list)
    confidence: float = 0.25
    iou: float = 0.50
    imgsz: int = 640
    max_det: int = 30
    tta: bool = False
    device: str = "auto"
    classes: list[str] = field(default_factory=list)


@dataclass
class SegmentationConfig:
    enabled: bool = True
    weights: str = "sam2.1_t.pt"
    allow_fallback: bool = True
    refine_boxes: bool = False
    min_mask_box_ratio: float = 0.40


@dataclass
class GeminiConfig:
    enabled: bool = True
    model: str = "gemini-3.5-flash-lite"
    api_key_env: str = "GEMINI_API_KEY"
    timeout_s: int = 60
    max_image_side: int = 1280
    gemini_weight: float = 0.80
    min_confidence: float = 0.35
    min_serving_multiplier: float = 0.20
    max_serving_multiplier: float = 4.00


@dataclass
class NutritionConfig:
    csv: str = "data/nutrition.csv"
    include_unknown: bool = False


@dataclass
class OutputConfig:
    dir: str = "outputs"


@dataclass
class Config:
    seed: int = 42
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    gemini: GeminiConfig = field(default_factory=GeminiConfig)
    nutrition: NutritionConfig = field(default_factory=NutritionConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_section(cls: type, data: Mapping[str, Any] | None) -> Any:
    if data is None:
        return cls()
    if not isinstance(data, Mapping):
        raise ConfigError(f"Expected a mapping for {cls.__name__}, got {type(data).__name__}")
    allowed = {item.name for item in fields(cls)}
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ConfigError(f"Unknown key(s) in {cls.__name__}: {', '.join(unknown)}")
    return cls(**dict(data))


def load_config(path: str | Path | None = "config.yaml") -> Config:
    """Load ``config.yaml``, falling back to code defaults.

    Relative paths are searched in the current directory first and then in the
    project root. The config file may omit any section.
    """
    config_path: Path | None = None
    if path is not None:
        candidate = Path(path)
        candidates = [candidate] if candidate.is_absolute() else [Path.cwd() / candidate, PROJECT_ROOT / candidate]
        config_path = next((item for item in candidates if item.is_file()), None)
        explicit = Path(path).name != "config.yaml"
        if config_path is None and explicit:
            raise FileNotFoundError(f"Config file not found: {path}")

    data: dict[str, Any] = {}
    if config_path is not None:
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, Mapping):
            raise ConfigError(f"Config root must be a mapping: {config_path}")
        data = dict(loaded)

    allowed = {"seed", "detector", "segmentation", "gemini", "nutrition", "output"}
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ConfigError(f"Unknown top-level config key(s): {', '.join(unknown)}")

    config = Config(
        seed=int(data.get("seed", 42)),
        detector=_build_section(DetectorConfig, data.get("detector")),
        segmentation=_build_section(SegmentationConfig, data.get("segmentation")),
        gemini=_build_section(GeminiConfig, data.get("gemini")),
        nutrition=_build_section(NutritionConfig, data.get("nutrition")),
        output=_build_section(OutputConfig, data.get("output")),
    )
    _validate(config)
    LOGGER.debug("Loaded configuration from %s", config_path or "<defaults>")
    return config


def _validate(config: Config) -> None:
    if not 0.0 <= config.detector.confidence <= 1.0:
        raise ConfigError("detector.confidence must be between 0 and 1")
    if not 0.0 <= config.detector.iou <= 1.0:
        raise ConfigError("detector.iou must be between 0 and 1")
    if config.detector.imgsz <= 0:
        raise ConfigError("detector.imgsz must be positive")
    if config.detector.open_vocab and not str(config.detector.open_vocab_weights).strip():
        raise ConfigError("detector.open_vocab_weights is required when open_vocab is true")
    if not 0.0 <= config.gemini.gemini_weight <= 1.0:
        raise ConfigError("gemini.gemini_weight must be between 0 and 1")
    if config.gemini.min_serving_multiplier <= 0 or config.gemini.max_serving_multiplier < config.gemini.min_serving_multiplier:
        raise ConfigError("Invalid Gemini serving multipliers")
    if not 0.0 <= config.gemini.min_confidence <= 1.0:
        raise ConfigError("gemini.min_confidence must be between 0 and 1")


def resolve_path(value: str | Path) -> Path:
    """Resolve a project-relative path against the project root."""
    path = Path(value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def load_env_file(path: str | Path | None = None) -> None:
    """Tiny .env loader so users do not need another dependency.

    Existing environment variables always win. Lines beginning with # are
    ignored, and simple single/double quotes around values are removed.
    """
    env_path = Path(path) if path else PROJECT_ROOT / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
