# Food detection data

`train.py` expects a standard YOLO detection dataset. This repository does
**not** bundle a training dataset, because food datasets are large and have
their own licenses.

## Expected folder layout

```
data/
  food.yaml
  food_detection/
    images/
      train/
      val/
      test/
    labels/
      train/
      val/
      test/
```

Each image has a `.txt` label file with one row per object:

```
class_id x_center y_center width height
```

All coordinates are normalized to 0-1. The class IDs must match the `names`
mapping in `data/food.yaml`. `data/food.yaml` is an example with common food
classes; **edit it to match your own export**.

## Where to get training data

Use a dataset whose license allows your intended use. Good starting points:

- **FoodSeg103 / UECFoodPixComplete**: food segmentation masks that can be
  converted to bounding boxes for detection training. Check the dataset license.
- **Roboflow Universe**: search for food-detection datasets and export in YOLO
  format. Verify each dataset's license and class quality.
- **Your own photos**: label 80-150+ images per class with CVAT or Label
  Studio, export YOLO format, and keep a held-out test split.

Aim for a train / validation / test split of roughly 70 / 15 / 15. Do not tune
thresholds or portions on the test split.

## Class names and nutrition

The pipeline ignores detections whose class cannot be mapped to
`data/nutrition.csv`. If you add a new class:

1. Add the label to `data/food.yaml`.
2. Add a row to `data/nutrition.csv` using the same snake_case label.
3. Put synonyms in the `aliases` column separated by `|`.

The nutrition values in this repo are approximate per-100-g educational values
inspired by public food-composition tables. For production, replace them with
a validated USDA FoodData Central or IFCT extract.

## Training command

```bash
python train.py --data data/food.yaml --model yolov8s.pt --epochs 100 --imgsz 640 --batch 16
```

For accuracy over speed, try `yolov8m.pt` or `yolov8l.pt` and 800 px images.
For edge/CPU inference, use `yolov8n.pt`. The best checkpoint is copied to
`weights/food_yolov8.pt`, which is the path in `config.yaml`.

## Measuring the mask-refinement improvement

```bash
python evaluate.py detection --data data/food.yaml --weights weights/food_yolov8.pt
python evaluate.py refine --data data/food.yaml --weights weights/food_yolov8.pt --limit 100
```

The second command compares YOLOv8 boxes with SAM2-mask-refined boxes using the
same ground truth. Use the measured result, not an assumed improvement.

## Calorie evaluation CSV

To measure portion + calorie accuracy you need ground-truth grams (and
optionally kcal) for held-out meal photos:

```csv
image,label,grams,kcal
meal_001.jpg,pizza,210,559
meal_001.jpg,banana,90,
```

- `image`: file name or path relative to `--images-dir`.
- `label`: detector class name or a nutrition alias.
- `grams`: weighed edible portion.
- `kcal`: optional; if omitted, calories are computed from the local nutrition
  table.
- Use one row per food item and include every item present in the image.

Then run:

```bash
python evaluate.py calories --csv data/calorie_eval.csv --images-dir path/to/images --weights weights/food_yolov8.pt
```

Add `--gemini` to measure the Gemini-enhanced pipeline (uses API credits).
