"""End-to-end meal analysis pipeline."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .config import Config, load_config
from .detector import YoloDetector, deduplicate_detections
from .gemini import GeminiError, GeminiPortionEstimator
from .models import Detection, FoodItem, FoodRecord, GeminiPortion, MealResult
from .nutrition import GENERIC_FOOD, NutritionDB
from .portion import PortionEstimator
from .render import draw_prompt_image
from .segmenter import Sam2Segmenter
from .utils import load_image, slugify

LOGGER = logging.getLogger(__name__)

# Detector labels for the plate/bowl/tableware itself. These are never food,
# even when a nutrition alias such as "bowl of rice" contains the same word.
NON_FOOD_LABELS = frozenset(
    {
        "bowl",
        "bottle",
        "chair",
        "cup",
        "dining_table",
        "dish",
        "fork",
        "glass",
        "knife",
        "mug",
        "plate",
        "spoon",
        "table",
        "tray",
        "wine_glass",
    }
)

# Class-agnostic proposals from the open-vocabulary detector. They are only
# kept when Gemini is available to turn the region into a named food.
PROPOSAL_LABELS = frozenset({"food", "meal"})


def _pop_warnings(component: Any) -> list[str]:
    if component is None:
        return []
    if hasattr(component, "pop_warnings"):
        return list(component.pop_warnings())
    messages = getattr(component, "warnings", None)
    if isinstance(messages, list):
        copied = list(messages)
        messages.clear()
        return copied
    return []


class FoodCaloriePipeline:
    """Detect -> segment -> estimate portions -> look up nutrition.

    The detector, segmenter, Gemini client, nutrition database, and portion
    fusion are injectable for testing and for swapping implementations.
    """

    def __init__(
        self,
        config: Config | None = None,
        detector: Any | None = None,
        segmenter: Any | None = None,
        gemini: Any | None = None,
        nutrition: NutritionDB | None = None,
        portion: PortionEstimator | None = None,
    ):
        self.config = config or load_config()
        self.nutrition = nutrition or NutritionDB(self.config.nutrition)
        self.detector = detector or YoloDetector(
            self.config.detector,
            prompts=self._detector_prompts(),
        )
        self.segmenter = segmenter if segmenter is not None else Sam2Segmenter(self.config.segmentation)
        self.gemini = gemini if gemini is not None else GeminiPortionEstimator(self.config.gemini)
        self.portion = portion or PortionEstimator(self.config.gemini)

    def _detector_prompts(self) -> list[str]:
        """Prompts for the open-vocabulary fallback, derived from nutrition labels."""
        prompts = [label.replace("_", " ") for label in self.nutrition.labels]
        # "food" is a class-agnostic proposal that Gemini can name later. The
        # tableware prompts let us report a container-only image clearly.
        prompts.extend(["food", "bowl", "plate", "dining table"])
        return list(dict.fromkeys(prompts))

    def _gemini_label_choices(self) -> list[str]:
        """Nutrition labels offered to Gemini so its names map to the local table."""
        return [label.replace("_", " ") for label in self.nutrition.labels]

    def analyze(
        self,
        image: str | Path | Image.Image,
        use_gemini: bool | None = None,
        serving_scale: float = 1.0,
    ) -> MealResult:
        started = time.perf_counter()
        pil_image = load_image(image)
        warnings: list[str] = []
        timings: dict[str, float] = {}
        meta: dict[str, Any] = {
            "pipeline": "FoodLens AI",
            "detector": getattr(self.detector, "backend", "yolov8"),
            "detector_weights": str(getattr(self.detector, "weights", "unknown")),
            "segmenter_weights": str(getattr(self.config.segmentation, "weights", "unknown")),
        }

        if not math_is_finite(serving_scale) or serving_scale <= 0:
            raise ValueError("serving_scale must be a positive number")
        if serving_scale > 4.0:
            warnings.append("Serving scale is above 4x; verify the portion estimate.")

        # 1) Detection
        start = time.perf_counter()
        raw_detections: list[Detection] = self.detector.detect(pil_image)
        timings["detection"] = time.perf_counter() - start
        warnings.extend(_pop_warnings(self.detector))
        if getattr(self.detector, "used_fallback", False):
            fallback_mode = getattr(self.detector, "mode", "coco")
            meta["used_fallback"] = True
            meta["fallback_mode"] = fallback_mode
            if fallback_mode == "open_vocab":
                meta["used_open_vocab_fallback"] = True
            else:
                meta["used_coco_fallback"] = True
            # The detector instance is cached between web requests, so repeat
            # this setup warning even after its first warnings were consumed.
            fallback_message = getattr(self.detector, "fallback_message", None)
            if fallback_message and fallback_message not in warnings:
                warnings.append(fallback_message)

        # Decide early whether Gemini will be asked. Generic "food" proposals
        # are only useful when a VLM can turn them into a named food.
        auto_gemini = use_gemini is None
        if auto_gemini:
            use_gemini = bool(self.config.gemini.enabled and getattr(self.gemini, "available", False))

        # 2) Keep labels that can be mapped to nutrition. This is crucial with
        # COCO fallback weights, which also detect people, tables, and utensils.
        detections: list[Detection] = []
        records: dict[int, FoodRecord] = {}
        proposal_indices: set[int] = set()
        ignored: list[str] = []
        non_food: list[str] = []
        for detection in raw_detections:
            detection.label = slugify(detection.label)
            if detection.label in NON_FOOD_LABELS:
                non_food.append(detection.label)
                continue
            record = self.nutrition.resolve(detection.label)
            if record is None and use_gemini and detection.label in PROPOSAL_LABELS:
                record = GENERIC_FOOD
            if record is None:
                ignored.append(detection.label)
                continue
            detection.index = len(detections) + 1
            detections.append(detection)
            records[detection.index] = record
            if detection.label in PROPOSAL_LABELS:
                proposal_indices.add(detection.index)

        if non_food:
            unique_non_food = sorted(set(non_food))
            meta["ignored_non_food"] = unique_non_food
            warnings.append(
                "Ignored container/tableware detections (not food): "
                + ", ".join(unique_non_food)
            )
        if ignored:
            unique = sorted(set(ignored))
            warnings.append(
                "Ignored detections without a nutrition mapping: " + ", ".join(unique)
            )
            if PROPOSAL_LABELS.intersection(unique):
                warnings.append(
                    "The open-vocabulary detector found a generic food region, "
                    "but Gemini is off. Enable Gemini to identify it, or train "
                    "food-specific weights."
                )
        if proposal_indices:
            meta["generic_food_proposals"] = len(proposal_indices)
        detector_labels = {detection.index: detection.label for detection in detections}
        if not detections:
            timings["total"] = time.perf_counter() - started
            meta["segmentation"] = "not run"
            meta["gemini_used"] = False
            if non_food:
                if getattr(self.detector, "mode", "coco") == "open_vocab":
                    warnings.append(
                        "The detector found a container but no food. Try a "
                        "clearer photo, adjust the confidence threshold, or "
                        "train food-specific YOLOv8 weights for this dish."
                    )
                else:
                    warnings.append(
                        "The detector found a container but no food. COCO fallback "
                        "weights cannot recognize curry, rice, or dal; train "
                        "food-specific YOLOv8 weights for this dish."
                    )
            warnings.append(
                "No mapped food detected. Use food-specific YOLOv8 weights or try a clearer photo."
            )
            return MealResult(
                image_width=pil_image.width,
                image_height=pil_image.height,
                warnings=warnings,
                meta=meta,
                timings=timings,
            )

        # 3) Detection-driven SAM2 segmentation
        segmentation_backend = "disabled"
        if self.config.segmentation.enabled and self.segmenter is not None:
            start = time.perf_counter()
            try:
                detections = self.segmenter.segment(pil_image, detections)
                segmentation_backend = str(getattr(self.segmenter, "backend", "sam2"))
            except Exception as exc:  # noqa: BLE001 - keep detections usable without masks
                warnings.append(f"Segmentation failed; continuing with boxes only: {exc}")
                segmentation_backend = "none"
            timings["segmentation"] = time.perf_counter() - start
            warnings.extend(_pop_warnings(self.segmenter))
        meta["segmentation"] = segmentation_backend

        # 4) Optional Gemini portion estimates on the numbered, segmented image.
        gemini_estimates: dict[int, GeminiPortion] = {}
        gemini_used = False
        if use_gemini:
            if self.gemini is None:
                warnings.append("Gemini requested but no Gemini client is configured.")
            else:
                start = time.perf_counter()
                try:
                    prompt_image = draw_prompt_image(pil_image, detections, show_masks=True)
                    gemini_estimates = self.gemini.estimate(
                        prompt_image,
                        detections,
                        label_choices=self._gemini_label_choices(),
                    )
                    gemini_used = bool(gemini_estimates)
                    if not gemini_used:
                        warnings.append("Gemini returned no portion estimates; using serving priors.")
                except GeminiError as exc:
                    warnings.append(f"Gemini portion estimate unavailable: {exc}")
                except Exception as exc:  # noqa: BLE001 - never fail the whole meal for a VLM error
                    LOGGER.exception("Unexpected Gemini error")
                    warnings.append(f"Gemini portion estimate failed: {exc}")
                timings["gemini"] = time.perf_counter() - start
        if not gemini_used and (use_gemini or (auto_gemini and self.config.gemini.enabled)):
            warnings.append(
                "No image-specific portion estimate. Set GEMINI_API_KEY for better portion accuracy."
            )
        if not gemini_used and getattr(self.detector, "mode", None) == "open_vocab":
            warnings.append(
                "Gemini is off, so zero-shot food labels were not checked. "
                "Turn Gemini on to correct names like white rice vs fried rice."
            )
        missing_gemini = [det.index for det in detections if det.index not in gemini_estimates]
        if gemini_used and missing_gemini:
            warnings.append(
                "Gemini did not return a portion for detection(s): "
                + ", ".join(f"#{index}" for index in missing_gemini)
            )
        meta["gemini_used"] = gemini_used
        meta["gemini_model"] = self.config.gemini.model if gemini_used else None

        # 4b) Gemini can correct zero-shot labels such as white rice vs fried
        # rice, and can name generic "food" proposals. The raw detector label is
        # kept for transparency. Proposals that Gemini cannot map are dropped
        # instead of receiving invented nutrition values.
        label_refinements: dict[str, dict[str, str]] = {}
        unresolved_proposals: set[int] = set(proposal_indices)
        if gemini_used:
            for index, portion in gemini_estimates.items():
                if index not in records:
                    continue
                refined = self.nutrition.resolve(portion.food_label) if portion.food_label else None
                if index in proposal_indices:
                    if refined is None:
                        continue
                    unresolved_proposals.discard(index)
                if refined is None or refined.label == records[index].label:
                    continue
                label_refinements[f"#{index}"] = {
                    "detector": detector_labels.get(index, records[index].label),
                    "gemini": refined.label,
                }
                records[index] = refined
        if unresolved_proposals:
            removed = [detection for detection in detections if detection.index in unresolved_proposals]
            detections = [
                detection for detection in detections if detection.index not in unresolved_proposals
            ]
            for index in unresolved_proposals:
                records.pop(index, None)
            if removed:
                warnings.append(
                    "Gemini could not map generic food region(s) to a known food; "
                    "ignored: " + ", ".join(f"#{detection.index}" for detection in removed)
                )
        if label_refinements:
            meta["gemini_label_refinements"] = label_refinements
        detections = deduplicate_detections(
            detections,
            label_of=lambda detection: records[detection.index].label,
        )
        if not detections:
            timings["total"] = time.perf_counter() - started
            meta["gemini_used"] = gemini_used
            meta["gemini_model"] = self.config.gemini.model if gemini_used else None
            warnings.append("No mapped food remained after Gemini label verification.")
            return MealResult(
                image_width=pil_image.width,
                image_height=pil_image.height,
                warnings=warnings,
                meta=meta,
                timings=timings,
            )

        # 5) Portion fusion + nutrition calculation
        start = time.perf_counter()
        items: list[FoodItem] = []
        for detection in detections:
            record = records[detection.index]
            estimate = self.portion.estimate(record, detection, gemini_estimates.get(detection.index))
            grams = estimate.grams * serving_scale
            macros = record.macros_for(grams)
            notes = estimate.notes
            refined_by_gemini = f"#{detection.index}" in label_refinements
            if refined_by_gemini:
                notes = (notes + " Food label checked by Gemini.").strip()
            if record.is_generic:
                notes = (notes + " Generic nutrition values used.").strip()
                display_name = f"{detection.label.replace('_', ' ').title()} (generic)"
            else:
                display_name = record.display_name
            if serving_scale != 1.0:
                notes = (notes + f" Portion scaled by {serving_scale:.2f}x.").strip()

            items.append(
                FoodItem(
                    label=record.label,
                    display_name=display_name,
                    grams=grams,
                    calories=record.calories_for(grams),
                    protein_g=macros["protein_g"],
                    carbs_g=macros["carbs_g"],
                    fat_g=macros["fat_g"],
                    fiber_g=macros["fiber_g"],
                    detection_confidence=detection.confidence,
                    portion_confidence=estimate.confidence,
                    portion_method=estimate.method,
                    box=detection.box,
                    mask=detection.mask,
                    notes=notes,
                    nutrition_source="generic" if record.is_generic else "local_csv",
                    detected_label=detection.label,
                    label_source="gemini" if refined_by_gemini else "detector",
                )
            )
        timings["nutrition"] = time.perf_counter() - start
        timings["total"] = time.perf_counter() - started

        meta["nutrition_source"] = str(getattr(self.nutrition, "path", "data/nutrition.csv"))
        return MealResult(
            image_width=pil_image.width,
            image_height=pil_image.height,
            items=items,
            warnings=warnings,
            meta=meta,
            timings=timings,
        )


def math_is_finite(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False
