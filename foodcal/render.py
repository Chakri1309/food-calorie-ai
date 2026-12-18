"""PIL-only visualization helpers (no display server required)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .models import Detection, MealResult
from .utils import load_image

PALETTE = [
    (255, 99, 71),
    (64, 186, 213),
    (255, 191, 0),
    (111, 207, 151),
    (186, 130, 255),
    (255, 135, 189),
    (112, 181, 249),
    (244, 162, 97),
    (144, 190, 109),
    (180, 167, 214),
]

_FONT_CANDIDATES = {
    False: [
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ],
    True: [
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ],
}


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    for candidate in _FONT_CANDIDATES[bold]:
        path = Path(candidate)
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    return right - left, bottom - top


def _draw_tag(
    draw: ImageDraw.ImageDraw,
    position: tuple[int, int],
    text: str,
    font: ImageFont.ImageFont,
    background: tuple[int, int, int],
    foreground: tuple[int, int, int] = (255, 255, 255),
    padding: int = 5,
) -> tuple[int, int, int, int]:
    text_width, text_height = _text_size(draw, text, font)
    x, y = position
    bounds = (x, y, x + text_width + padding * 2, y + text_height + padding * 2)
    draw.rounded_rectangle(bounds, radius=4, fill=background)
    draw.text((x + padding, y + padding), text, fill=foreground, font=font)
    return bounds


def _paste_overlay(base: Image.Image, overlay: Image.Image) -> Image.Image:
    return Image.alpha_composite(base.convert("RGBA"), overlay.convert("RGBA")).convert("RGB")


def _draw_masks(image: Image.Image, detections: Sequence[Detection], alpha: int = 72) -> Image.Image:
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    for position, detection in enumerate(detections):
        if detection.mask is None:
            continue
        color = PALETTE[position % len(PALETTE)]
        mask = Image.fromarray(detection.mask.astype(np.uint8) * 255, mode="L")
        fill = Image.new("RGBA", image.size, (*color, alpha))
        overlay.paste(fill, (0, 0), mask)
    return _paste_overlay(image, overlay)


def _draw_detection_tags(
    image: Image.Image,
    detections: Sequence[Detection],
    label_builder,
    prompt_mode: bool = False,
) -> Image.Image:
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    base = max(12, int(min(image.size) * 0.023))
    font = _font(base, bold=True)
    small_font = _font(max(11, int(base * 0.82)), bold=False)

    for position, detection in enumerate(detections):
        color = PALETTE[position % len(PALETTE)]
        box = detection.box
        width = 3 if prompt_mode else 2
        draw.rounded_rectangle(box.as_list(), radius=4, outline=color, width=width)

        badge_radius = max(10, int(base * 0.72))
        cx, cy = int(box.x1 + badge_radius + 4), int(box.y1 + badge_radius + 4)
        if cy + badge_radius > image.height:
            cy = max(badge_radius + 2, int(box.y2 - badge_radius - 4))
        draw.ellipse(
            [cx - badge_radius, cy - badge_radius, cx + badge_radius, cy + badge_radius],
            fill=color,
            outline=(255, 255, 255),
            width=2,
        )
        number = str(detection.index)
        number_size = _text_size(draw, number, font)
        draw.text(
            (cx - number_size[0] / 2, cy - number_size[1] / 2 - 2),
            number,
            font=font,
            fill=(20, 20, 20) if sum(color) > 500 else (255, 255, 255),
        )

        label = label_builder(detection)
        text_width, text_height = _text_size(draw, label, small_font)
        x = int(max(2, min(box.x1, image.width - text_width - 10)))
        y = int(max(2, box.y1 - text_height - 10))
        if y < 2:
            y = int(min(image.height - text_height - 10, box.y1 + 2))
        _draw_tag(draw, (x, y), label, small_font, color, foreground=(20, 20, 20) if sum(color) > 500 else (255, 255, 255))

    return canvas


def draw_prompt_image(
    image: str | Path | Image.Image,
    detections: Sequence[Detection],
    show_masks: bool = True,
) -> Image.Image:
    """The numbered image sent to Gemini; labels ground its portion estimates."""
    canvas = load_image(image)
    if show_masks:
        canvas = _draw_masks(canvas, detections)

    def label(detection: Detection) -> str:
        return f"{detection.index}. {detection.label.replace('_', ' ')}"

    canvas = _draw_detection_tags(canvas, detections, label, prompt_mode=True)
    return canvas


def render_result(image: str | Path | Image.Image, result: MealResult, show_masks: bool = True) -> Image.Image:
    """Create the annotated result shown in the app and CLI."""
    canvas = load_image(image)
    detections = [
        Detection(
            index=index,
            label=item.display_name,
            confidence=item.confidence,
            box=item.box,
            mask=item.mask,
        )
        for index, item in enumerate(result.items, start=1)
        if item.box is not None
    ]
    if show_masks:
        canvas = _draw_masks(canvas, detections, alpha=60)

    def label(item: Detection) -> str:
        food = result.items[item.index - 1]
        return f"#{item.index} {food.display_name}  {food.grams:.0f} g  {food.calories:.0f} kcal"

    canvas = _draw_detection_tags(canvas, detections, label)

    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    base = max(13, int(min(canvas.size) * 0.027))
    title_font = _font(base, bold=True)
    body_font = _font(max(11, int(base * 0.70)))
    width = canvas.width
    panel_width = min(int(width * 0.72), 620)
    panel_height = int(base * 3.25)
    margin = max(10, int(width * 0.018))
    draw.rounded_rectangle(
        [margin, margin, margin + panel_width, margin + panel_height],
        radius=12,
        fill=(16, 22, 28, 220),
        outline=(255, 255, 255, 40),
        width=1,
    )

    if result.items:
        title = f"Total  {result.total_calories:.0f} kcal   |   {result.total_grams:.0f} g"
        macros = (
            f"P {result.total_protein_g:.0f} g   C {result.total_carbs_g:.0f} g   "
            f"F {result.total_fat_g:.0f} g   Fiber {result.total_fiber_g:.0f} g"
        )
    else:
        title = "No food detected"
        macros = "Try a clearer photo or lower the confidence threshold."
    draw.text((margin + 16, margin + 12), title, font=title_font, fill=(255, 255, 255, 255))
    draw.text((margin + 16, margin + 14 + base + 8), macros, font=body_font, fill=(208, 217, 225, 255))
    draw.text(
        (margin + 16, margin + 14 + base * 2 + 2),
        "FoodLens AI  |  YOLOv8 + SAM2 + Gemini optional",
        font=body_font,
        fill=(150, 165, 178, 255),
    )

    return _paste_overlay(canvas, overlay)


def save_image(image: Image.Image, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, quality=94)
    return destination
