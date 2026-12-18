from __future__ import annotations

import io

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient
from PIL import Image

import server
from foodcal.models import Box, FoodItem, MealResult


def _png_bytes(width: int = 200, height: int = 160) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (240, 235, 225)).save(buffer, format="PNG")
    return buffer.getvalue()


def _fake_result(image: Image.Image, use_gemini: bool = False) -> MealResult:
    return MealResult(
        image_width=image.width,
        image_height=image.height,
        items=[
            FoodItem(
                label="pizza",
                display_name="Pizza",
                grams=200.0,
                calories=532.0,
                protein_g=22.0,
                carbs_g=66.0,
                fat_g=20.0,
                fiber_g=4.6,
                detection_confidence=0.9,
                portion_confidence=0.8,
                portion_method="serving_prior",
                box=Box(10, 10, 180, 120),
                notes="Standard serving used.",
                nutrition_source="local_csv",
            )
        ],
        warnings=["Demo warning"],
        meta={
            "detector": "yolov8",
            "detector_weights": "fake.pt",
            "segmentation": "sam2",
            "gemini_used": use_gemini,
            "gemini_model": None,
        },
        timings={"detection": 0.1, "total": 0.2},
    )


@pytest.fixture()
def client(monkeypatch) -> TestClient:
    class FakePipeline:
        def analyze(self, image, use_gemini=None, serving_scale=1.0):
            return _fake_result(image, bool(use_gemini))

    monkeypatch.setattr(server, "get_pipeline", lambda *args, **kwargs: FakePipeline())
    return TestClient(server.app)


def test_health_and_config(client):
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert "gemini_available" in health.json()

    config = client.get("/api/config")
    assert config.status_code == 200
    payload = config.json()
    assert payload["max_upload_mb"] > 0
    assert payload["confidence"] == pytest.approx(0.25)
    assert "gemini_model" in payload


def test_samples_are_listed_and_served(client):
    response = client.get("/api/samples")
    assert response.status_code == 200
    samples = response.json()["samples"]
    assert samples
    assert samples[0]["url"].startswith("/api/samples/")
    image = client.get(samples[0]["url"])
    assert image.status_code == 200
    assert image.headers["content-type"].startswith("image/")


def test_analyze_returns_result_and_annotated_image(client):
    response = client.post(
        "/api/analyze",
        files={"image": ("meal.png", _png_bytes(), "image/png")},
        data={
            "confidence": "0.30",
            "tta": "false",
            "use_sam": "true",
            "use_gemini": "false",
            "serving_scale": "1.0",
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["source_image"] == "meal.png"
    assert payload["result"]["totals"]["calories"] == pytest.approx(532.0)
    assert payload["result"]["items"][0]["display_name"] == "Pizza"
    assert payload["annotated_image"].startswith("data:image/jpeg;base64,")


def test_analyze_rejects_invalid_image(client):
    response = client.post(
        "/api/analyze",
        files={"image": ("notes.txt", b"not an image", "text/plain")},
    )
    assert response.status_code == 400
    assert "readable" in response.json()["detail"]


def test_analyze_rejects_missing_gemini_key(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    response = client.post(
        "/api/analyze",
        files={"image": ("meal.png", _png_bytes(), "image/png")},
        data={"use_gemini": "true"},
    )
    assert response.status_code == 400
    assert "GEMINI_API_KEY" in response.json()["detail"]


def test_unknown_api_route_returns_json_404(client):
    response = client.get("/api/does-not-exist")
    assert response.status_code == 404
    assert response.json()["detail"] == "API route not found"
