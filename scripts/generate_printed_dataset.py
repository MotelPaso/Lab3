#!/usr/bin/env python3
"""Genera el dataset impreso de 20 caracteres chinos.

Cada clase produce ``BASES_PER_CLASS`` renders base desde 14 fuentes CJK y
``VARIANTS_PER_BASE`` variantes aumentadas por render. Las variantes de un mismo
render comparten ``group_id`` para que los splits no filtren imágenes casi
idénticas entre train y test.

Uso:
    .venv/bin/python scripts/generate_printed_dataset.py [--force]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import config  # noqa: E402


def render_base(char: str, font_path: Path, font_size: int, rng: np.random.Generator) -> np.ndarray:
    """Renderiza un carácter centrado en un lienzo cuadrado en escala de grises."""
    font = ImageFont.truetype(str(font_path), int(font_size), index=config.FONT_FACE_SC)
    canvas = Image.new("L", (config.RAW_SIZE, config.RAW_SIZE), 0)
    draw = ImageDraw.Draw(canvas)

    jitter_x, jitter_y = rng.integers(-6, 7, size=2)
    stroke_width = int(rng.integers(0, 2))
    draw.text(
        (config.RAW_SIZE / 2 + jitter_x, config.RAW_SIZE / 2 + jitter_y),
        char,
        font=font,
        fill=255,
        anchor="mm",
        stroke_width=stroke_width,
        stroke_fill=255,
    )
    return np.array(canvas, dtype=np.uint8)


def augment(base: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """Aplica rotación, escala, grosor, desenfoque, ruido y polaridad."""
    height, width = base.shape
    angle = float(rng.uniform(-5.0, 5.0))
    scale = float(rng.uniform(0.95, 1.05))
    shift_x, shift_y = rng.uniform(-4.0, 4.0, size=2)

    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, scale)
    matrix[0, 2] += shift_x
    matrix[1, 2] += shift_y
    glyph = cv2.warpAffine(
        base, matrix, (width, height), flags=cv2.INTER_LINEAR, borderValue=0
    )

    thickness_roll = float(rng.random())
    kernel = np.ones((3, 3), dtype=np.uint8)
    if thickness_roll < 0.20:
        glyph = cv2.erode(glyph, kernel, iterations=1)
        thickness = "erode"
    elif thickness_roll > 0.80:
        glyph = cv2.dilate(glyph, kernel, iterations=int(rng.integers(1, 3)))
        thickness = "dilate"
    else:
        thickness = "none"

    blur_sigma = float(rng.choice([0.0, 0.0, 0.6, 1.2]))
    if blur_sigma > 0:
        glyph = cv2.GaussianBlur(glyph, (0, 0), blur_sigma)

    light_background = bool(rng.integers(0, 2))
    if light_background:
        background = int(rng.integers(230, 251))
        foreground = int(rng.integers(10, 41))
    else:
        background = int(rng.integers(5, 36))
        foreground = int(rng.integers(215, 251))

    image = background + (glyph.astype(np.float32) / 255.0) * (foreground - background)

    noise_sigma = float(rng.uniform(0.0, 6.0))
    if noise_sigma > 0:
        image = image + rng.normal(0.0, noise_sigma, size=image.shape)
    image = np.clip(image, 0, 255).astype(np.uint8)

    params = {
        "angle": round(angle, 2),
        "scale": round(scale, 3),
        "shift": [round(float(shift_x), 2), round(float(shift_y), 2)],
        "thickness": thickness,
        "blur": blur_sigma,
        "noise": round(noise_sigma, 2),
        "light_bg": light_background,
    }
    return image, params


def save_png(image: np.ndarray, path: Path) -> None:
    """Guarda una imagen PNG usando PIL (soporta rutas unicode)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path, format="PNG", optimize=True)


def make_contact_sheet(rows: list[np.ndarray], path: Path, per_row: int = 8) -> None:
    """Compone una grilla con ejemplos preprocesados y etiquetas numéricas."""
    label_width = 34
    cell = 64
    gap = 2
    sheet = np.zeros(
        (len(rows) * (cell + gap) + gap, label_width + per_row * (cell + gap) + gap),
        dtype=np.uint8,
    )
    for i, row_images in enumerate(rows):
        y = gap + i * (cell + gap)
        cv2.putText(
            sheet,
            f"{i:02d}",
            (4, y + cell // 2 + 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            200,
            1,
            cv2.LINE_AA,
        )
        for j, image in enumerate(row_images[:per_row]):
            x = label_width + gap + j * (cell + gap)
            sheet[y : y + cell, x : x + cell] = image
    path.parent.mkdir(parents=True, exist_ok=True)
    success, buffer = cv2.imencode(".png", sheet)
    if not success:
        raise RuntimeError("No se pudo codificar la grilla de ejemplos")
    path.write_bytes(buffer.tobytes())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Sobrescribe imágenes existentes (por defecto se omiten).",
    )
    args = parser.parse_args()

    fonts = config.check_fonts()
    config.PRINTED_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    examples: list[np.ndarray] = []

    for class_id, char in enumerate(config.CLASSES):
        class_dir = config.PRINTED_IMAGES_DIR / char
        class_dir.mkdir(parents=True, exist_ok=True)

        for base_index in range(config.BASES_PER_CLASS):
            rng = np.random.default_rng(
                config.SEED * 100_000 + class_id * 1_000 + base_index
            )
            font_path = fonts[base_index % len(fonts)]
            font_size = int(rng.integers(88, 113))
            base = render_base(char, font_path, font_size, rng)
            group_id = f"{class_id:02d}-{base_index:03d}"

            for variant in range(config.VARIANTS_PER_BASE):
                image, params = augment(base, rng)
                filename = f"{class_id:02d}_{base_index:03d}_{variant}.png"
                path = class_dir / filename
                if args.force or not path.exists():
                    save_png(image, path)

                records.append(
                    {
                        "path": path.relative_to(config.PROJECT_ROOT).as_posix(),
                        "label": char,
                        "class_id": class_id,
                        "source": "printed",
                        "font": font_path.name,
                        "variant": variant,
                        "group_id": group_id,
                        "params": json.dumps(params, ensure_ascii=False),
                    }
                )

                if base_index < 8:
                    from src.preprocess import preprocess_path

                    examples.append(preprocess_path(path, size=config.IMG_SIZE))

        print(f"[{class_id + 1:02d}/{len(config.CLASSES)}] {char}: {len(records)} filas")

    metadata = pd.DataFrame.from_records(records, columns=config.META_COLUMNS)
    config.PRINTED_DIR.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(config.PRINTED_METADATA_PATH, index=False, encoding="utf-8")

    grouped = (
        metadata.groupby("label", sort=False)
        .size()
        .reindex(config.CLASSES, fill_value=0)
    )
    if (grouped != config.SAMPLES_PER_CLASS).any():
        raise RuntimeError(f"Conteo por clase inesperado:\n{grouped}")

    rows = [
        examples[i * 8 : (i + 1) * 8] for i in range(len(config.CLASSES))
    ]
    sheet_path = config.REPORTS_DIR / "printed_examples_preprocessed.png"
    make_contact_sheet(rows, sheet_path)

    print(f"\nImágenes: {len(metadata)} ({config.SAMPLES_PER_CLASS} por clase)")
    print(f"Metadatos: {config.PRINTED_METADATA_PATH}")
    print(f"Grilla: {sheet_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
