"""Run food detection, segmentation, portion estimation, and nutrition lookup.

Examples:
    python predict.py data/samples/margherita_pizza.jpg
    python predict.py meal.jpg --no-gemini --no-sam
    python predict.py meal.jpg --weights weights/food_yolov8.pt --output outputs/meal.jpg
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from foodcal.config import load_config, load_env_file, resolve_path
from foodcal.pipeline import FoodCaloriePipeline
from foodcal.render import render_result, save_image
from foodcal.utils import (
    confidence_label,
    ensure_dir,
    load_image,
    save_json,
    setup_logging,
    utc_timestamp,
)

LOGGER = logging.getLogger("foodcal.predict")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Estimate food portions and calories from one image.")
    parser.add_argument("image", type=Path, help="Path to a meal image")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="YAML configuration file")
    parser.add_argument("--weights", help="Override YOLOv8 weights")
    parser.add_argument("--sam-weights", help="Override SAM2 weights")
    parser.add_argument("--conf", type=float, help="Detector confidence threshold (0-1)")
    parser.add_argument("--imgsz", type=int, help="Detection image size")
    parser.add_argument("--device", help="auto, cpu, 0, ...")
    parser.add_argument("--tta", action="store_true", help="Enable detector test-time augmentation")
    parser.add_argument("--no-sam", action="store_true", help="Disable SAM2 and use boxes only")
    parser.add_argument("--no-gemini", action="store_true", help="Disable Gemini and use serving priors")
    parser.add_argument("--serving-scale", type=float, default=1.0, help="Multiply all portion estimates")
    parser.add_argument("--output", type=Path, help="Annotated image output path")
    parser.add_argument("--json", type=Path, help="JSON result output path")
    parser.add_argument("--log-level", default="WARNING", help="DEBUG, INFO, WARNING, ERROR")
    return parser


def _print_results(result, annotated_path: Path, json_path: Path) -> None:
    print()
    print("FoodLens AI | meal analysis")
    print("-" * 76)
    header = f"{'#':<3}{'Food':<28}{'Portion':>9}  {'Calories':>10}  {'Confidence':>10}  Method"
    print(header)
    print("-" * 76)
    for number, item in enumerate(result.items, start=1):
        confidence = f"{item.confidence * 100:.0f}%"
        name = item.display_name if len(item.display_name) <= 26 else item.display_name[:23] + "..."
        print(
            f"{number:<3}{name:<28}{item.grams:>7.0f} g  "
            f"{item.calories:>8.0f} kcal  {confidence:>10}  {item.portion_method}"
        )
    print("-" * 76)
    summary = result.summary()
    print(
        f"TOTAL {summary['grams']:.0f} g | {summary['calories']:.0f} kcal | "
        f"P {summary['protein_g']:.0f} g | C {summary['carbs_g']:.0f} g | "
        f"F {summary['fat_g']:.0f} g | Fiber {summary['fiber_g']:.0f} g"
    )
    print(f"Overall item confidence: {confidence_label(result.confidence)} ({result.confidence * 100:.0f}%)")
    print(f"Segmentation: {result.meta.get('segmentation', 'unknown')} | Gemini used: {result.meta.get('gemini_used', False)}")
    if result.warnings:
        print()
        print("Notes / warnings")
        for warning in dict.fromkeys(result.warnings):
            print(f"  - {warning}")
    print()
    print(f"Annotated image: {annotated_path}")
    print(f"JSON result:     {json_path}")
    print("Estimates are approximate and are not medical or dietary advice.")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    load_env_file()
    if not args.image.is_file():
        print(f"Image not found: {args.image}")
        return 2

    config = load_config(args.config)
    if args.weights:
        config.detector.weights = args.weights
    if args.sam_weights:
        config.segmentation.weights = args.sam_weights
    if args.conf is not None:
        config.detector.confidence = args.conf
    if args.imgsz is not None:
        config.detector.imgsz = args.imgsz
    if args.device:
        config.detector.device = args.device
    if args.tta:
        config.detector.tta = True
    if args.no_sam:
        config.segmentation.enabled = False
    if args.no_gemini:
        config.gemini.enabled = False

    try:
        image = load_image(args.image)
        pipeline = FoodCaloriePipeline(config)
        result = pipeline.analyze(
            image,
            use_gemini=False if args.no_gemini else None,
            serving_scale=args.serving_scale,
        )

        output_dir = ensure_dir(resolve_path(config.output.dir))
        annotated_path = args.output or output_dir / f"{args.image.stem}_annotated.jpg"
        json_path = args.json or output_dir / f"{args.image.stem}.json"
        annotated = render_result(image, result)
        save_image(annotated, annotated_path)

        payload = {
            "schema_version": "1.0",
            "analyzed_at": utc_timestamp(),
            "source_image": str(args.image),
            **result.to_dict(),
        }
        save_json(payload, json_path)
        _print_results(result, annotated_path, json_path)
        return 0
    except KeyboardInterrupt:
        print("Interrupted.")
        return 130
    except Exception as exc:  # noqa: BLE001 - top-level CLI should be friendly
        LOGGER.debug("Analysis failed", exc_info=True)
        print(f"Analysis failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
