"""Optional Gemini REST client for image-specific portion estimation.

Using the raw REST endpoint keeps dependencies small and makes the request
easy to inspect. The API key is read from the environment and sent in a
header, never written to logs or outputs.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import time
from typing import Any, Sequence

import requests
from PIL import Image

from .config import GeminiConfig
from .models import Detection, GeminiPortion
from .utils import load_image, slugify

LOGGER = logging.getLogger(__name__)

API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"

SYSTEM_INSTRUCTION = """You are a careful food identification and portion estimation model.
You receive a meal photo with numbered detector boxes. For every provided
detection ID, identify the food and estimate the edible weight in grams.
Use the detector label as a hint, not as ground truth. Choose the most
specific common food name supported by the image; for example, report plain
white rice when the rice is white, and fried rice only when it clearly looks
fried. Use visual evidence: apparent scale, plate or bowl size, food height,
number of pieces, and how much of the container is filled. Ignore packaging
and inedible parts.

Rules:
- Return exactly one item for every requested detection ID, and no new IDs.
- food_label must be a short common English food name, not a brand name.
- Correct the detector hint when the image shows a different food.
- Do not output calories or nutrition facts; another component handles those.
- If the food is ambiguous, use the closest generic name and lower confidence.
- Confidence must reflect uncertainty about the gram estimate, not food identity.
- Notes must be one short sentence at most.
"""

RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "food_label": {"type": "string"},
                    "estimated_grams": {"type": "number"},
                    "confidence": {"type": "number"},
                    "notes": {"type": "string"},
                },
                "required": ["id", "food_label", "estimated_grams", "confidence"],
            },
        }
    },
    "required": ["items"],
}


class GeminiError(RuntimeError):
    """Raised when Gemini cannot return a usable portion estimate."""


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise GeminiError("Gemini response did not contain JSON") from None
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise GeminiError(f"Could not parse Gemini JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise GeminiError("Gemini JSON root must be an object")
    return payload


class GeminiPortionEstimator:
    def __init__(self, config: GeminiConfig | None = None):
        self.config = config or GeminiConfig()

    @property
    def api_key(self) -> str | None:
        value = os.getenv(self.config.api_key_env, "").strip()
        return value or None

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def _encode_image(self, image: Image.Image | str) -> str:
        pil_image = load_image(image)
        max_side = max(256, int(self.config.max_image_side))
        pil_image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        pil_image.save(buffer, format="JPEG", quality=90, optimize=True)
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    def _prompt(
        self,
        detections: Sequence[Detection],
        label_choices: Sequence[str] | None = None,
    ) -> str:
        lines = [
            "Identify the food and estimate the edible portion size of each numbered detection.",
            "",
            "Detections:",
        ]
        for detection in detections:
            confidence = detection.confidence
            mask_note = ""
            if detection.mask is not None:
                mask_note = f", mask covers {detection.mask_fill * 100:.0f}% of box"
            lines.append(
                f"#{detection.index}: detector hint "
                f"'{detection.label.replace('_', ' ')}' "
                f"(detector confidence {confidence:.2f}{mask_note})"
            )
        if label_choices:
            lines.extend(
                [
                    "",
                    "Prefer one of these known food labels when it fits:",
                    ", ".join(label_choices),
                    "",
                    "If none fit, use the closest short common food name.",
                ]
            )
        lines.extend(
            [
                "",
                "Return JSON with one entry per detection: "
                "id, food_label (short common name), estimated_grams, "
                "confidence (0-1), and optional notes.",
                "Correct a detector hint when the image clearly shows a different food.",
                "The image is annotated only to show which food belongs to which ID.",
            ]
        )
        return "\n".join(lines)

    def _request(
        self,
        annotated_image: Image.Image | str,
        detections: Sequence[Detection],
        label_choices: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        key = self.api_key
        if not key:
            raise GeminiError(f"{self.config.api_key_env} is not set")
        url = f"{API_ROOT}/{self.config.model}:generateContent"
        body = {
            "systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": self._prompt(detections, label_choices)},
                        {
                            "inlineData": {
                                "mimeType": "image/jpeg",
                                "data": self._encode_image(annotated_image),
                            }
                        },
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
                "responseSchema": RESPONSE_SCHEMA,
            },
        }
        headers = {"Content-Type": "application/json", "x-goog-api-key": key}
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                response = requests.post(url, json=body, headers=headers, timeout=self.config.timeout_s)
                if response.status_code in {429, 500, 502, 503, 504} and attempt == 0:
                    time.sleep(1.5)
                    continue
                if response.status_code >= 400:
                    detail = response.text[:500].strip()
                    raise GeminiError(f"Gemini API error {response.status_code}: {detail}")
                return response.json()
            except (requests.RequestException, ValueError) as exc:
                last_error = exc
                if attempt == 0:
                    time.sleep(1.5)
                    continue
                break
        raise GeminiError(f"Gemini request failed: {last_error}")

    def estimate(
        self,
        annotated_image: Image.Image | str,
        detections: Sequence[Detection],
        label_choices: Sequence[str] | None = None,
    ) -> dict[int, GeminiPortion]:
        """Return gram estimates keyed by 1-based detection ID."""
        if not detections:
            return {}
        payload = self._request(annotated_image, detections, label_choices)
        candidates = payload.get("candidates") or []
        if not candidates:
            raise GeminiError("Gemini returned no candidates (possibly blocked by safety filters)")
        parts = (candidates[0].get("content") or {}).get("parts") or []
        text = "".join(part.get("text", "") for part in parts if isinstance(part, dict))
        if not text.strip():
            reason = candidates[0].get("finishReason", "unknown")
            raise GeminiError(f"Gemini returned an empty response (finishReason={reason})")
        return self.parse_items(_extract_json(text), {detection.index for detection in detections})

    @staticmethod
    def parse_items(payload: dict[str, Any], valid_ids: set[int]) -> dict[int, GeminiPortion]:
        items = payload.get("items")
        if not isinstance(items, list):
            raise GeminiError("Gemini JSON is missing the 'items' array")
        results: dict[int, GeminiPortion] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            item_id = item.get("id")
            if isinstance(item_id, bool) or not isinstance(item_id, int) or item_id not in valid_ids:
                LOGGER.warning("Ignoring Gemini item with invalid id: %r", item_id)
                continue
            if item_id in results:
                continue
            grams = item.get("estimated_grams")
            confidence = item.get("confidence", 0.5)
            if isinstance(grams, bool) or not isinstance(grams, (int, float)):
                LOGGER.warning("Ignoring Gemini item %s with non-numeric grams", item_id)
                continue
            grams = float(grams)
            if not 1.0 <= grams <= 5000.0:
                LOGGER.warning("Ignoring implausible Gemini portion for item %s: %.1f g", item_id, grams)
                continue
            try:
                confidence = float(confidence)
            except (TypeError, ValueError):
                confidence = 0.5
            confidence = min(1.0, max(0.0, confidence))
            notes = str(item.get("notes") or "").strip()[:240]
            raw_label = str(item.get("food_label") or "").strip()[:80]
            food_label = slugify(raw_label) if raw_label else ""
            results[item_id] = GeminiPortion(
                grams=grams,
                confidence=confidence,
                notes=notes,
                food_label=food_label,
            )
        if not results:
            raise GeminiError("Gemini returned no valid portion estimates")
        return results
