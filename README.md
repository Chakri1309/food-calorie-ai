# FoodLens AI

**Detection-driven food recognition, portion estimation, and calorie lookup from a single meal photo.**

FoodLens AI combines an open-vocabulary YOLO-World food detector, SAM2 segmentation, optional Gemini label checks and portion estimates, and a small local nutrition table. The web app is a **React frontend** backed by a **Python FastAPI server**; every stage is inspectable, every number is traceable, and the whole pipeline runs end to end on CPU.

![FoodLens AI demo result](docs/demo_result.jpg)

*Real run on `data/samples/chicken_curry_rice.jpg` using the open-vocabulary YOLO-World fallback and SAM2. YOLO-World proposed the rice and curry regions; Gemini corrected the zero-shot `cake`/`food` labels to white rice and chicken curry, estimated 174 g and 240 g, and the local nutrition table returned 586 kcal total. Overall item confidence: 20%. This is a demo of the flow, not an accuracy benchmark.*

---

## Why detection-driven?

A segmentation model alone does not know what is food, and a vision-language model alone can hallucinate entire meals. FoodLens uses the detector as the gate:

1. **YOLO-World proposes food regions.** Prompts come from the nutrition table, so rice, curry, and dal can be found without training. A fine-tuned YOLOv8 detector is used instead when `weights/food_yolov8.pt` exists. Detections that cannot map to nutrition are dropped, so people, tables, and utensils never receive calories.
2. **SAM2 is prompted with those boxes.** Segmentation only runs on regions the detector already considers food, which reduces irrelevant masks and compute.
3. **The numbered, masked image goes to Gemini (optional).** Gemini checks the food name and estimates edible grams per detection instead of guessing the whole meal. A generic `food` proposal is kept only when Gemini can name it as a known food.
4. **A local table converts grams to calories and macros.** No API is required for the final nutrition calculation.

This is the "detection-driven segmentation" idea: detection supplies *what* and *where*, segmentation supplies *shape*, and portion estimation supplies *how much*.

## Architecture

```mermaid
flowchart LR
    A[Meal photo] --> B[YOLO-World or trained YOLOv8]
    B --> C{Nutrition mapping?}
    C -- No --> X[Drop non-food / unknown]
    C -- Yes --> D[SAM2 box prompts]
    D --> E[Masks + clean ROIs]
    E --> F[Gemini label + portion<br/>optional]
    F --> G[Portion fusion<br/>VLM + serving prior]
    G --> H[(data/nutrition.csv<br/>per 100 g)]
    H --> I[Calories + macros]
    E --> J[Annotated image + JSON]
    I --> J
```

| Stage | Default | What it contributes |
|---|---|---|
| Detection | YOLO-World (`yolov8s-worldv2.pt`) or `weights/food_yolov8.pt` | Food class, box, confidence; zero-shot labels are approximate |
| Segmentation | SAM2.1 tiny (`sam2.1_t.pt`) | Pixel mask per detected food |
| Label check + portion | Gemini 3.5 Flash-Lite, optional | Corrected food name and image-specific edible grams |
| Portion fusion | Serving prior + Gemini, bounded | Stable gram estimate |
| Nutrition | `data/nutrition.csv` | kcal, protein, carbs, fat, fiber |

The web layer is deliberately thin: **React (Vite) → `/api` → FastAPI → `FoodCaloriePipeline`**. FastAPI serves the production React build from `frontend/dist` and keeps the model pipelines warm between requests.

## Quickstart

Requires **Python 3.10+** and **Node 20.19+** (Node is only needed to build the React UI).

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Run the included demo from the CLI (works without a Gemini key):

```bash
python predict.py data/samples/margherita_pizza.jpg --no-gemini --log-level INFO
```

The first run downloads `yolov8s-worldv2.pt` and `sam2.1_t.pt` through Ultralytics. Outputs are written to `outputs/`:

- `<name>_annotated.jpg` — boxes, masks, portions, calories
- `<name>.json` — machine-readable result, warnings, timings, metadata

### Web app (React + FastAPI)

Build the React app once, then let FastAPI serve the static build:

```bash
cd frontend
npm install
npm run build
cd ..

python server.py
# open http://127.0.0.1:8000
```

The API keeps loaded YOLO/SAM2 models warm between requests. Upload a photo or pick a bundled demo image; the UI exposes detector confidence, TTA, SAM2, Gemini label/portion checks, and a portion-scale control.

For frontend development with hot reload, run two terminals:

```bash
# Terminal 1: Python API on :8000
python server.py --reload

# Terminal 2: Vite dev server on :5173 with /api proxy
cd frontend
npm run dev
```

Open `http://127.0.0.1:5173` during development. Interactive API documentation is at `http://127.0.0.1:8000/docs`.

### Web API

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | API version and Gemini availability |
| `GET /api/config` | Default detector/segmentation settings for the UI |
| `GET /api/samples` | Bundled demo images |
| `GET /api/samples/{name}` | Serve a demo image |
| `POST /api/analyze` | Multipart upload + settings → result JSON + annotated JPEG data URL |

`POST /api/analyze` accepts `image`, `confidence`, `tta`, `use_sam`, `use_gemini`, and `serving_scale` form fields. Uploads are limited to 15 MB and validated as readable images. Model inference is serialized so a cached pipeline is never used concurrently.

### Optional Gemini setup

Without a key, the pipeline uses per-food standard serving sizes, clearly marks the method as `serving_prior`, and leaves zero-shot detector labels unchanged with a warning. With a key, Gemini also checks each food name against the local nutrition labels and corrects mistakes such as white rice vs. fried rice.

```bash
cp .env.example .env
# edit .env and set GEMINI_API_KEY=...
```

The key is read from the environment, sent in the `x-goog-api-key` header, and never written to results or logs. Gemini failures degrade gracefully to priors. The configured model is `gemini-3.5-flash-lite`; change `gemini.model` in `config.yaml` if your key uses a different model.

## Training a food detector

This repository **does not bundle a food detection dataset**. The default YOLO-World fallback can find rice and curry from the nutrition labels, but its labels are zero-shot approximations. For measured accuracy, use a dataset whose license fits your use case (FoodSeg103, UECFoodPixComplete, a Roboflow export, or your own labeled photos). See [`data/README.md`](data/README.md) for the expected YOLO layout and class/nutrition mapping. When `weights/food_yolov8.pt` exists, it takes precedence over the open-vocabulary fallback.

```bash
python train.py --data data/food.yaml --model yolov8s.pt --epochs 100 --imgsz 640 --batch 16
```

What the training wrapper does:

- seeds Python, NumPy, and PyTorch for reproducibility;
- trains with early stopping, cosine LR, and deterministic settings;
- validates the **best checkpoint** explicitly;
- copies `best.pt` to `weights/food_yolov8.pt`;
- writes the run snapshot (`foodcal_run.json`) plus `reports/train_*.json` and `.md`.

For more accuracy, try `yolov8m.pt` or `yolov8l.pt` with `--imgsz 800`. For CPU/edge use, `yolov8n.pt` is faster.

## Evaluation

Three evaluation paths are provided. Run them on **your** labeled data and report the measured result; no mAP or calorie-accuracy number is assumed by this repository.

### 1. Standard detector validation

```bash
python evaluate.py detection --data data/food.yaml --weights weights/food_yolov8.pt
```

Reports mAP@50, mAP@50-95, precision, and recall through Ultralytics.

### 2. Does SAM2 mask refinement help?

```bash
python evaluate.py refine --data data/food.yaml --weights weights/food_yolov8.pt --limit 100
```

This runs raw YOLO boxes and SAM2-mask-refined boxes against the same ground truth, then reports mAP@50, mAP@50-95, and the delta. Enable `segmentation.refine_boxes` only if the measured delta is positive on your split.

### 3. End-to-end calorie accuracy

Create a long-form CSV with weighed portions:

```csv
image,label,grams,kcal
meal_001.jpg,pizza,210,559
meal_001.jpg,banana,90,
```

`kcal` is optional; when omitted it is computed from `data/nutrition.csv`. Every food item in the image should have a row.

```bash
python evaluate.py calories --csv data/calorie_eval.csv --images-dir path/to/images \
  --weights weights/food_yolov8.pt
```

Add `--gemini` to measure the Gemini-enhanced path (uses API credits). Reports include meal calorie MAE/MAPE, portion MAE, detection recall, per-image errors, and warnings.

## Project structure

```text
food-calorie-ai/
├── server.py                  # FastAPI API + serves the React build
├── predict.py                 # Single-image inference CLI
├── train.py                   # Reproducible YOLOv8 training
├── evaluate.py                # Detection / refinement / calorie benchmarks
├── config.yaml                # Central configuration
├── frontend/
│   ├── package.json
│   ├── vite.config.js         # Dev server + /api proxy
│   ├── index.html
│   └── src/
│       ├── App.jsx            # Upload, settings, results UI
│       ├── api.js             # Fetch client for the FastAPI endpoints
│       ├── styles.css         # Responsive design system
│       └── main.jsx
├── foodcal/
│   ├── config.py              # Dataclass config + .env loader
│   ├── detector.py            # YOLO-World / YOLOv8 adapter, dedup, fallback
│   ├── segmenter.py           # SAM2 box prompts, ellipse fallback
│   ├── gemini.py              # Optional Gemini REST client
│   ├── portion.py             # VLM + prior fusion and guardrails
│   ├── nutrition.py           # Alias-tolerant CSV lookup
│   ├── pipeline.py            # End-to-end orchestration
│   ├── render.py              # PIL annotations (no display needed)
│   ├── metrics.py             # COCO-style mAP@50 / mAP@50-95
│   ├── evaluation.py          # Dataset loaders + benchmarks
│   ├── models.py              # Box, Detection, MealResult, ...
│   └── utils.py               # Image, seed, JSON, logging helpers
├── data/
│   ├── nutrition.csv          # Editable per-100 g nutrition table
│   ├── food.yaml              # Example class mapping (edit for your data)
│   ├── README.md              # Dataset layout and labeling guidance
│   └── samples/               # Demo image + attribution
├── docs/demo_result.jpg       # Real annotated output used above
├── tests/                     # 76 tests: core pipeline + API, no downloads
├── weights/                   # Trained detector artifacts (gitignored)
└── outputs/ reports/ runs/    # Generated results (gitignored)
```

## Configuration

All defaults live in [`config.yaml`](config.yaml). Paths are relative to the project root.

| Key | Purpose |
|---|---|
| `detector.weights` | Fine-tuned food detector; missing file triggers open-vocabulary fallback |
| `detector.open_vocab` | Enable YOLO-World when custom weights are missing |
| `detector.open_vocab_weights` | `yolov8s-worldv2.pt` open-vocabulary checkpoint |
| `detector.open_vocab_prompts` | Override prompts; empty derives them from `data/nutrition.csv` plus tableware and `food` |
| `detector.fallback_weights` | `yolov8s.pt` COCO fallback if YOLO-World cannot load |
| `detector.confidence` | Low threshold (0.25) to catch side dishes |
| `segmentation.weights` | SAM2 checkpoint, downloaded on first use |
| `segmentation.allow_fallback` | Ellipse masks when SAM2 is unavailable |
| `segmentation.refine_boxes` | Shrink boxes to mask extents; validate first |
| `gemini.enabled` | Allow optional Gemini label checks and portion estimates |
| `gemini.gemini_weight` | Blend weight for Gemini vs. serving prior |
| `gemini.min/max_serving_multiplier` | Reject implausible VLM portions |
| `nutrition.include_unknown` | Keep unmapped detections with generic values (off by default) |

## How portions are computed

Gemini may also return `food_label`. When that label maps to the nutrition table, it replaces the detector label for nutrition lookup; the original detector class remains in `detected_label`. Generic `food` proposals are kept only when Gemini can name them as a known food.

For each mapped detection:

```text
prior = typical_serving_g from nutrition.csv

if Gemini is available and confident enough:
    bounded = clip(gemini_grams, 0.2 * prior, 4.0 * prior)
    grams   = 0.8 * bounded + 0.2 * prior
else:
    grams   = prior

calories = kcal_per_100g * grams / 100
```

Portion confidence combines Gemini confidence, detector confidence, and mask quality; it is intentionally conservative. The blended estimate is clipped to at least 1 g. Serving scaling from the CLI and web UI is applied after fusion and recorded in the notes.

## Accuracy and limitations

- **No labeled food dataset is bundled.** The default open-vocabulary detector can recognize rice, curry, and dal because its prompts come from the nutrition table, but its labels are zero-shot approximations. Train on your own labeled data for measured accuracy.
- **Do not report a mAP number you have not measured.** The `evaluate.py` commands exist so results are tied to a dataset, weights, split, and seed.
- **Segment masks do not guarantee better boxes.** Mask refinement is measured with `evaluate.py refine`; it can help or hurt depending on the data.
- **Portions are the largest error source.** A single RGB image has no reliable scale. Gemini helps, but it can still be confidently wrong; the serving prior and bounds limit the damage.
- **Nutrition values are approximate** educational values, not a validated USDA/IFCT extract. Replace `data/nutrition.csv` for production use.
- **Empty detections are handled explicitly.** Images with no mapped food return an empty result and a warning instead of inventing calories.
- **A bowl is not a food.** Container/tableware labels such as `bowl` and `plate` are ignored instead of being fuzzy-matched to an alias like `bowl of rice`. When only a container is found, the result says so rather than inventing calories.
- **Zero-shot labels can be wrong.** YOLO-World may call a rice ring `cake` or a curry plate `food`. Gemini checks the label against the nutrition table when enabled; without it the result warns that labels are approximate. This is not a measured mAP result. Train food-specific weights for reliable class labels.
- **This is not a medical or dietary tool.**

## Reproducibility

- Fixed seed in `config.yaml`; `seed_everything` covers Python, NumPy, and PyTorch.
- Training uses deterministic settings and records the full config, environment, dataset path, and command in `foodcal_run.json`.
- Evaluation reports include the environment, configuration, split, weights, and warnings.
- Unit tests inject fake detector/segmenter/Gemini components, so core logic and the API run without downloading models:

```bash
pip install -r requirements-dev.txt
pytest
```

## Demo image attribution

`data/samples/margherita_pizza.jpg` is a resized version of **"Margherita pizza on plate"** by **Shisma**, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Source: [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Margherita_pizza_on_plate.jpg). See [`data/samples/ATTRIBUTION.md`](data/samples/ATTRIBUTION.md). The image is a demo input only and is not part of any training or evaluation dataset.

## License

MIT. See [`LICENSE`](LICENSE).
