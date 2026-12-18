from __future__ import annotations

import pytest

from foodcal.config import ConfigError, load_config


def test_load_default_config():
    config = load_config("config.yaml")
    assert config.detector.imgsz == 640
    assert config.detector.open_vocab is True
    assert config.detector.open_vocab_weights.endswith(".pt")
    assert config.segmentation.weights.startswith("sam2")
    assert 0 <= config.gemini.gemini_weight <= 1


def test_partial_config_uses_defaults(tmp_path):
    path = tmp_path / "custom.yaml"
    path.write_text("seed: 7\ndetector:\n  confidence: 0.5\n", encoding="utf-8")
    config = load_config(path)
    assert config.seed == 7
    assert config.detector.confidence == 0.5
    assert config.detector.weights.endswith(".pt")


def test_unknown_config_key_raises(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("detector:\n  confidence: 0.5\n  magic: true\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_invalid_confidence_raises(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("detector:\n  confidence: 2.0\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_missing_explicit_config_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")
