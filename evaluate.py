"""Evaluation CLI.

    python evaluate.py detection --data data/food.yaml --weights weights/food_yolov8.pt
    python evaluate.py refine --data data/food.yaml --weights weights/food_yolov8.pt --limit 100
    python evaluate.py calories --csv data/calorie_eval.csv --weights weights/food_yolov8.pt
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from foodcal.config import Config, load_config, load_env_file, resolve_path
from foodcal.evaluation import (
    calorie_benchmark,
    detection_validation,
    metric_table,
    refine_benchmark,
)
from foodcal.utils import environment_info, save_json, seed_everything, setup_logging, utc_timestamp

LOGGER = logging.getLogger("foodcal.evaluate")


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output", type=Path, help="Report output path (.json)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate FoodLens AI pipelines.")
    parser.add_argument("--log-level", default="INFO", help="DEBUG, INFO, WARNING, ERROR")
    subparsers = parser.add_subparsers(dest="command", required=True)

    detection = subparsers.add_parser("detection", help="Standard YOLOv8 mAP evaluation")
    _common(detection)
    detection.add_argument("--data", type=Path, required=True, help="YOLO dataset YAML")
    detection.add_argument("--weights", help="YOLOv8 weights (defaults to config)")
    detection.add_argument("--split", default="val", help="Dataset split name (val/test)")
    detection.add_argument("--imgsz", type=int, default=640)
    detection.add_argument("--batch", type=int, default=16)
    detection.add_argument("--device", default="auto")

    refine = subparsers.add_parser("refine", help="Compare YOLO boxes vs SAM2-refined boxes")
    _common(refine)
    refine.add_argument("--data", type=Path, required=True, help="YOLO dataset YAML")
    refine.add_argument("--weights", help="YOLOv8 weights (defaults to config)")
    refine.add_argument("--sam-weights", help="SAM2 weights (defaults to config)")
    refine.add_argument("--split", default="val")
    refine.add_argument("--limit", type=int, help="Only evaluate the first N images")
    refine.add_argument("--conf", type=float, default=0.001, help="Low threshold for AP evaluation")
    refine.add_argument("--iou", type=float, default=0.70, help="NMS IoU for evaluation")

    calories = subparsers.add_parser("calories", help="Evaluate calorie and portion estimates")
    _common(calories)
    calories.add_argument("--csv", type=Path, required=True, help="Long-form calorie test CSV")
    calories.add_argument("--images-dir", type=Path, help="Base directory for CSV image paths")
    calories.add_argument("--weights", help="YOLOv8 weights (defaults to config)")
    calories.add_argument("--sam-weights", help="SAM2 weights (defaults to config)")
    calories.add_argument("--limit", type=int, help="Only evaluate the first N meal images")
    calories.add_argument("--serving-scale", type=float, default=1.0)
    calories.add_argument("--gemini", action="store_true", help="Use Gemini portion estimates")
    return parser


def _handle_common(args: argparse.Namespace) -> Config:
    load_env_file()
    setup_logging(args.log_level)
    config = load_config(args.config)
    seed_everything(config.seed)
    if getattr(args, "weights", None):
        config.detector.weights = args.weights
    if getattr(args, "sam_weights", None):
        config.segmentation.weights = args.sam_weights
    return config


def _write_report(result: dict, args: argparse.Namespace, title: str, config) -> tuple[Path, Path]:
    if args.output:
        json_path = args.output
    else:
        json_path = resolve_path("reports") / f"{args.command}_{utc_timestamp().replace(':', '-')}.json"
    snippet = metric_table(result)
    payload = {
        "generated_at": utc_timestamp(),
        "title": title,
        "environment": environment_info(),
        "config": config.to_dict(),
        "result": result,
    }
    json_path = save_json(payload, json_path)
    markdown_path = json_path.with_suffix(".md")
    lines = [
        f"# {title}",
        "",
        f"Generated: {payload['generated_at']}",
        "",
        snippet,
        "",
    ]
    if result.get("warnings"):
        lines.extend(["## Warnings", ""])
        lines.extend(f"- {warning}" for warning in result["warnings"])
        lines.append("")
    lines.extend(
        [
            "> Homemade/restaurant portions vary. Treat these estimates as approximate.",
            "",
            f"Full JSON: `{json_path.name}`",
        ]
    )
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, markdown_path


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = _handle_common(args)
    try:
        if args.command == "detection":
            result = detection_validation(
                weights=config.detector.weights,
                data_yaml=args.data,
                split=args.split,
                imgsz=args.imgsz,
                batch=args.batch,
                device=args.device,
            )
            title = "YOLOv8 detection evaluation"
        elif args.command == "refine":
            result = refine_benchmark(
                config=config,
                data_yaml=args.data,
                split=args.split,
                limit=args.limit,
                conf=args.conf,
                iou=args.iou,
            )
            title = "Detection-driven segmentation benchmark"
        elif args.command == "calories":
            use_gemini = bool(args.gemini)
            if use_gemini and not os.getenv(config.gemini.api_key_env):
                print(f"--gemini requested but {config.gemini.api_key_env} is not set.")
                return 2
            result = calorie_benchmark(
                config=config,
                csv_path=args.csv,
                images_dir=args.images_dir,
                use_gemini=use_gemini,
                serving_scale=args.serving_scale,
                limit=args.limit,
            )
            title = "End-to-end calorie estimation evaluation"
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2

        json_path, markdown_path = _write_report(result, args, title, config)
        print()
        print(title)
        print(metric_table(result))
        print()
        print(f"JSON report:     {json_path}")
        print(f"Markdown report: {markdown_path}")
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI friendly error
        LOGGER.debug("Evaluation failed", exc_info=True)
        print(f"Evaluation failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
