"""FoodLens AI web API.

FastAPI backend for the React frontend. It keeps model loading out of the
browser, caches the detector/segmenter pipeline between requests, and serves
the production React build from ``frontend/dist`` when present.

Run:
    python server.py
    python server.py --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import argparse
import base64
import io
import logging
import os
import threading
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from foodcal import __version__
from foodcal.config import PROJECT_ROOT, load_config, load_env_file
from foodcal.pipeline import FoodCaloriePipeline
from foodcal.render import render_result
from foodcal.utils import load_image, utc_timestamp

LOGGER = logging.getLogger("foodcal.api")
load_env_file()

SAMPLE_DIR = PROJECT_ROOT / "data" / "samples"
DIST_DIR = PROJECT_ROOT / "frontend" / "dist"
ASSETS_DIR = DIST_DIR / "assets"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
ANALYSIS_LOCK = threading.Lock()

SAMPLE_CREDITS = {
    "margherita_pizza.jpg": "Photo: Shisma / CC BY 4.0",
    "white_rice.jpg": "Photo: Calgary Reviews / CC BY 2.0",
    "chicken_curry_rice.jpg": "Photo: E4024 / CC BY-SA 4.0",
}

app = FastAPI(
    title="FoodLens AI API",
    description="Detection-driven food recognition, portion estimation, and calorie lookup.",
    version=__version__,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=8)
def get_pipeline(confidence: float, tta: bool, use_sam: bool) -> FoodCaloriePipeline:
    """Create one pipeline per analysis configuration and reuse loaded models."""
    config = load_config()
    config.detector.confidence = confidence
    config.detector.tta = tta
    config.segmentation.enabled = use_sam
    LOGGER.info(
        "Creating pipeline (confidence=%.2f, tta=%s, sam=%s)",
        confidence,
        tta,
        use_sam,
    )
    return FoodCaloriePipeline(config)


def _sample_files() -> list[Path]:
    if not SAMPLE_DIR.is_dir():
        return []
    return sorted(
        path for path in SAMPLE_DIR.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
    )


def _sample_by_name(name: str) -> Path:
    if Path(name).name != name:
        raise HTTPException(status_code=404, detail="Sample image not found")
    for path in _sample_files():
        if path.name == name:
            return path
    raise HTTPException(status_code=404, detail="Sample image not found")


@app.get("/api/health")
def health() -> dict:
    config = load_config()
    return {
        "status": "ok",
        "version": __version__,
        "gemini_available": bool(os.getenv(config.gemini.api_key_env)),
        "gemini_model": config.gemini.model,
    }


@app.get("/api/config")
def client_config() -> dict:
    """Defaults and capabilities the React UI needs before the first analysis."""
    config = load_config()
    return {
        "detector_weights": config.detector.weights,
        "fallback_weights": config.detector.fallback_weights,
        "confidence": config.detector.confidence,
        "tta": config.detector.tta,
        "sam_enabled": config.segmentation.enabled,
        "sam_weights": config.segmentation.weights,
        "gemini_available": bool(os.getenv(config.gemini.api_key_env)),
        "gemini_model": config.gemini.model,
        "serving_scale": 1.0,
        "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
    }


@app.get("/api/samples")
def samples() -> dict:
    items = []
    for path in _sample_files():
        label = path.stem.replace("_", " ").title()
        items.append(
            {
                "name": path.name,
                "label": label,
                "url": f"/api/samples/{quote(path.name)}",
                "credit": SAMPLE_CREDITS.get(path.name),
            }
        )
    return {"samples": items}


@app.get("/api/samples/{name}")
def sample_image(name: str) -> FileResponse:
    return FileResponse(_sample_by_name(name))


@app.post("/api/analyze")
def analyze(
    image: UploadFile = File(...),
    confidence: float = Form(0.25, ge=0.05, le=0.95),
    tta: bool = Form(False),
    use_sam: bool = Form(True),
    use_gemini: bool = Form(False),
    serving_scale: float = Form(1.0, gt=0.1, le=4.0),
) -> JSONResponse:
    """Run the full meal analysis and return the result plus annotated JPEG."""
    if use_gemini:
        config = load_config()
        if not os.getenv(config.gemini.api_key_env):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Gemini was requested but {config.gemini.api_key_env} is not set. "
                    "Uncheck Gemini or add the key to .env."
                ),
            )

    raw = image.file.read(MAX_UPLOAD_BYTES + 1)
    if not raw:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )

    try:
        pil_image = load_image(Image.open(io.BytesIO(raw)))
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail="The upload is not a readable JPEG, PNG, or WebP image.",
        ) from exc

    source_name = Path(image.filename or "meal.jpg").name
    analysis_confidence = round(float(confidence), 3)
    try:
        pipeline = get_pipeline(analysis_confidence, bool(tta), bool(use_sam))
        # Model inference is serialized so one loaded pipeline is never used by
        # two request threads at once.
        with ANALYSIS_LOCK:
            result = pipeline.analyze(
                pil_image,
                use_gemini=bool(use_gemini),
                serving_scale=float(serving_scale),
            )
            annotated = render_result(pil_image, result)
    except Exception as exc:  # noqa: BLE001 - return an actionable API error
        LOGGER.exception("Analysis failed for %s", source_name)
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}") from exc

    buffer = io.BytesIO()
    annotated.save(buffer, format="JPEG", quality=92, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    payload = {
        "analyzed_at": utc_timestamp(),
        "source_image": source_name,
        "result": result.to_dict(),
        "annotated_image": f"data:image/jpeg;base64,{encoded}",
    }
    LOGGER.info(
        "Analyzed %s in %.1fs (%d food item(s))",
        source_name,
        result.timings.get("total", 0.0),
        len(result.items),
    )
    return JSONResponse(payload)


# ------------------------------------------------------------------ frontend
if ASSETS_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")


@app.get("/", include_in_schema=False)
def index():
    build = DIST_DIR / "index.html"
    if build.is_file():
        return FileResponse(build)
    return JSONResponse(
        {
            "message": "FoodLens AI API is running, but the React build is missing.",
            "next": "cd frontend && npm install && npm run build",
            "docs": "/docs",
        }
    )


@app.get("/{full_path:path}", include_in_schema=False)
def spa_fallback(full_path: str):
    if full_path == "api" or full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API route not found")
    if not DIST_DIR.is_dir():
        raise HTTPException(status_code=404, detail="Frontend build not found")
    candidate = (DIST_DIR / full_path).resolve()
    dist_root = DIST_DIR.resolve()
    if candidate.is_relative_to(dist_root) and candidate.is_file():
        return FileResponse(candidate)
    build = DIST_DIR / "index.html"
    if build.is_file():
        return FileResponse(build)
    raise HTTPException(status_code=404, detail="Frontend build not found")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the FoodLens AI web server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true", help="Reload on code changes")
    args = parser.parse_args(argv)
    if args.reload:
        uvicorn.run("server:app", host=args.host, port=args.port, reload=True)
    else:
        uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
