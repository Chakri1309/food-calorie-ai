"""Portion fusion: Gemini's image-specific estimate + a standard-serving prior."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import GeminiConfig
from .models import Detection, FoodRecord, GeminiPortion


@dataclass(frozen=True)
class PortionResult:
    grams: float
    confidence: float
    method: str
    notes: str = ""


class PortionEstimator:
    """Blend a VLM estimate with a per-food serving prior and guardrails.

    Why a prior? A VLM can be confidently wrong about grams. The prior keeps
    predictions in a plausible range; the Gemini estimate supplies the
    image-specific portion signal. When Gemini is unavailable, the standard
    serving is used and flagged as a lower-confidence estimate.
    """

    def __init__(self, config: GeminiConfig | None = None):
        self.config = config or GeminiConfig()

    def estimate(
        self,
        record: FoodRecord,
        detection: Detection,
        gemini: GeminiPortion | None = None,
    ) -> PortionResult:
        prior = max(1.0, float(record.typical_serving_g))
        cfg = self.config

        if gemini is not None and gemini.confidence >= cfg.min_confidence:
            low = prior * cfg.min_serving_multiplier
            high = prior * cfg.max_serving_multiplier
            bounded = float(np.clip(gemini.grams, low, high))
            weight = cfg.gemini_weight
            grams = weight * bounded + (1.0 - weight) * prior
            # Portion confidence combines the VLM's confidence and detector confidence.
            confidence = 0.55 * gemini.confidence + 0.25 * detection.confidence + 0.10
            if record.is_generic:
                confidence -= 0.15
            notes = gemini.notes.strip()
            method = "gemini+prior"
        else:
            grams = prior
            confidence = 0.32 + 0.12 * detection.confidence
            method = "serving_prior"
            notes = "Standard serving used; no image-specific portion estimate."
            if gemini is not None:
                notes += " Gemini estimate was below the confidence threshold."

        # A clean mask is a small extra signal that the ROI is trustworthy.
        if detection.mask is not None and 0.10 <= detection.mask_fill <= 0.95:
            confidence += 0.04
        if record.is_generic:
            confidence = min(confidence, 0.30)
        confidence = float(np.clip(confidence, 0.05, 0.95))
        grams = float(max(1.0, grams))

        return PortionResult(
            grams=grams,
            confidence=confidence,
            method=method,
            notes=notes,
        )
