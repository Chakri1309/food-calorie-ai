"""Train a food-specific YOLOv8 detector with reproducible settings.

Example:
    python train.py --data data/food.yaml --model yolov8s.pt --epochs 100

Ultralytics writes the full run (weights, curves, confusion matrix, args) to
runs/train/<name>. A compact metrics report is also written to reports/.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

import yaml

from foodcal.config import load_config, resolve_path
from foodcal.utils import (
    environment_info,
    ensure_dir,
    run_name,
    save_json,
    seed_everything,
    setup_logging,
    utc_timestamp,
)

LOGGER = logging.getLogger("foodcal.train")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a YOLOv8 food detector.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--data", type=Path, default=Path("data/food.yaml"), help="YOLO dataset YAML")
    parser.add_argument("--model", default="yolov8s.pt", help="Base checkpoint: yolov8n/s/m/l/x.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="auto", help="auto, cpu, 0, 0,1")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=25, help="Early-stopping patience")
    parser.add_argument("--seed", type=int, help="Override config seed")
    parser.add_argument("--project", type=Path, default=Path("runs/train"))
    parser.add_argument("--name", help="Run name (defaults to a timestamp)")
    parser.add_argument("--copy-to", type=Path, default=Path("weights/food_yolov8.pt"))
    parser.add_argument("--no-copy", action="store_true", help="Do not copy best.pt to weights/")
    parser.add_argument("--cache", action="store_true", help="Cache images in RAM (needs memory)")
    parser.add_argument("--log-level", default="INFO")
    return parser


def _extract_metrics(validation) -> dict:
    results = {}
    for key, value in (getattr(validation, "results_dict", {}) or {}).items():
        try:
            results[key] = float(value)
        except (TypeError, ValueError):
            continue
    speed = {}
    for key, value in (getattr(validation, "speed", {}) or {}).items():
        try:
            speed[key] = float(value)
        except (TypeError, ValueError):
            continue
    return {"metrics": results, "speed_ms": speed}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    config = load_config(args.config)
    seed = int(args.seed if args.seed is not None else config.seed)
    seed_everything(seed, deterministic=True)

    if not args.data.is_file():
        print(f"Dataset YAML not found: {args.data}")
        print("Create data/food.yaml and point it at a YOLO-format dataset. See data/README.md.")
        return 2
    dataset = yaml.safe_load(args.data.read_text(encoding="utf-8")) or {}
    for key in ("train", "val", "names"):
        if key not in dataset:
            print(f"Dataset YAML must contain '{key}': {args.data}")
            return 2

    try:
        from ultralytics import YOLO
    except ImportError:
        print("Ultralytics is not installed. Run: pip install -r requirements.txt")
        return 2

    name = args.name or run_name("food_yolov8")
    project_dir = ensure_dir(args.project)
    LOGGER.info("Training %s for %d epochs on %s", args.model, args.epochs, args.data)
    LOGGER.info("Results: %s", project_dir / name)

    train_kwargs = {
        "data": str(args.data),
        "epochs": int(args.epochs),
        "imgsz": int(args.imgsz),
        "batch": int(args.batch),
        "project": str(project_dir),
        "name": name,
        "exist_ok": False,
        "pretrained": True,
        "optimizer": "auto",
        "patience": int(args.patience),
        "seed": seed,
        "deterministic": True,
        "workers": int(args.workers),
        "cache": bool(args.cache),
        "cos_lr": True,
        "close_mosaic": 10,
        "plots": True,
        "verbose": True,
        "save": True,
        "val": True,
    }
    if args.device and args.device != "auto":
        train_kwargs["device"] = args.device

    try:
        model = YOLO(args.model)
        model.train(**train_kwargs)
        run_dir = Path(getattr(model.trainer, "save_dir", project_dir / name))
        best_path = run_dir / "weights" / "best.pt"
        if not best_path.is_file():
            raise RuntimeError(f"Training finished but best.pt was not found at {best_path}")

        # Evaluate the best checkpoint explicitly so the report is tied to the
        # artifact that inference will actually use.
        best_model = YOLO(str(best_path))
        val_kwargs = {
            "data": str(args.data),
            "split": "val",
            "imgsz": int(args.imgsz),
            "batch": int(args.batch),
            "plots": False,
            "verbose": True,
        }
        if args.device and args.device != "auto":
            val_kwargs["device"] = args.device
        validation = best_model.val(**val_kwargs)
        validation_metrics = _extract_metrics(validation)

        copied_path = None
        if not args.no_copy:
            copy_target = args.copy_to if args.copy_to.is_absolute() else resolve_path(args.copy_to)
            ensure_dir(copy_target.parent)
            shutil.copy2(best_path, copy_target)
            copied_path = copy_target
            LOGGER.info("Best weights copied to %s", copy_target)

        # Keep a self-contained snapshot next to the model artifacts.
        snapshot = {
            "created_at": utc_timestamp(),
            "command": " ".join([Path(sys.executable).name, *sys.argv]),
            "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            "config": config.to_dict(),
            "environment": environment_info(),
            "dataset_yaml": str(args.data),
            "run_dir": str(run_dir),
            "best_weights": str(best_path),
            "copied_weights": str(copied_path) if copied_path else None,
            "validation": validation_metrics,
        }
        snapshot_path = run_dir / "foodcal_run.json"
        save_json(snapshot, snapshot_path)
        reports_dir = resolve_path("reports")
        report_path = save_json(snapshot, reports_dir / f"train_{name}.json")
        (reports_dir / f"train_{name}.md").write_text(
            "\n".join(
                [
                    f"# Training run: {name}",
                    "",
                    f"- Dataset: `{args.data}`",
                    f"- Base model: `{args.model}`",
                    f"- Epochs: {args.epochs}",
                    f"- Image size: {args.imgsz}",
                    f"- Seed: {seed}",
                    "",
                    "## Validation",
                    "",
                    "| Metric | Value |",
                    "|---|---:|",
                    *[
                        f"| {key} | {value:.4f} |"
                        for key, value in validation_metrics["metrics"].items()
                    ],
                    "",
                    f"Best weights: `{best_path}`",
                    "",
                ]
            ),
            encoding="utf-8",
        )

        print()
        print("Training complete")
        print(f"Best weights:  {copied_path or best_path}")
        print(f"Run directory: {run_dir}")
        print(f"Report:        {report_path}")
        for key, value in validation_metrics["metrics"].items():
            print(f"  {key}: {value:.4f}")
        return 0
    except KeyboardInterrupt:
        print("Training interrupted.")
        return 130
    except Exception as exc:  # noqa: BLE001 - top-level friendly error
        LOGGER.debug("Training failed", exc_info=True)
        print(f"Training failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
