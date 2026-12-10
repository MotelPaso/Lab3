"""Tests del pipeline de preprocesamiento."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src import config
from src.preprocess import (
    binarize,
    center_by_mass,
    crop_to_content,
    preprocess_image,
    preprocess_path,
    to_gray,
)


def synthetic_glyph(background: int = 0, foreground: int = 255) -> np.ndarray:
    """Dibuja un carácter sintético simple sobre un lienzo de 96x96."""
    canvas = np.full((96, 96), background, dtype=np.uint8)
    cv2.putText(
        canvas,
        "A",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.6,
        foreground,
        3,
        cv2.LINE_AA,
    )
    return canvas


def test_output_shape_dtype_range() -> None:
    result = preprocess_image(synthetic_glyph(), size=64)
    assert result.shape == (64, 64)
    assert result.dtype == np.uint8
    assert result.min() >= 0 and result.max() <= 255
    assert np.count_nonzero(result) > 0


def test_preprocess_returns_ordered_intermediate_stages() -> None:
    result, stages = preprocess_image(synthetic_glyph(), return_intermediate=True)
    assert set(stages) == {
        "gray",
        "binary",
        "cleaned",
        "cropped",
        "resized",
        "centered",
    }
    assert stages["centered"].shape == result.shape == (64, 64)
    assert np.array_equal(stages["centered"], result)


@pytest.mark.parametrize("threshold", ["otsu", "adaptive", "fixed"])
@pytest.mark.parametrize("morph", ["none", "open", "close"])
def test_threshold_and_morphology_options(threshold: str, morph: str) -> None:
    result = preprocess_image(
        synthetic_glyph(), threshold=threshold, morph=morph, size=64
    )
    assert result.shape == (64, 64)
    assert result.dtype == np.uint8
    assert np.count_nonzero(result) > 0


def test_determinism() -> None:
    image = synthetic_glyph()
    first = preprocess_image(image)
    second = preprocess_image(image)
    assert np.array_equal(first, second)


def test_polarity_invariance() -> None:
    dark_on_light = synthetic_glyph(background=245, foreground=20)
    light_on_dark = synthetic_glyph(background=10, foreground=240)
    a = preprocess_image(dark_on_light)
    b = preprocess_image(light_on_dark)

    mask_a = a > 127
    mask_b = b > 127
    intersection = np.count_nonzero(mask_a & mask_b)
    union = np.count_nonzero(mask_a | mask_b)
    iou = intersection / union
    correlation = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])

    assert union > 0
    assert iou > 0.95
    assert correlation > 0.99


def test_crop_removes_borders() -> None:
    canvas = np.zeros((100, 100), dtype=np.uint8)
    canvas[30:60, 20:50] = 255
    cropped = crop_to_content(canvas, pad_ratio=0.1)
    ys, xs = np.nonzero(cropped)
    assert cropped.shape[0] == cropped.shape[1]
    assert ys.min() >= 1 and xs.min() >= 1
    assert ys.max() <= cropped.shape[0] - 2
    assert xs.max() <= cropped.shape[1] - 2


def test_center_by_mass() -> None:
    canvas = np.zeros((64, 64), dtype=np.uint8)
    canvas[5:15, 5:15] = 255
    centered = center_by_mass(canvas)
    moments = cv2.moments(centered, binaryImage=True)
    cx = moments["m10"] / moments["m00"]
    cy = moments["m01"] / moments["m00"]
    assert abs(cx - 32) <= 2
    assert abs(cy - 32) <= 2


def test_blank_image_raises() -> None:
    blank = np.zeros((32, 32), dtype=np.uint8)
    with pytest.raises(ValueError):
        preprocess_image(blank)


def test_to_gray_channels() -> None:
    rgb = np.zeros((10, 10, 3), dtype=np.uint8)
    rgba = np.zeros((10, 10, 4), dtype=np.uint8)
    assert to_gray(np.zeros((10, 10), dtype=np.uint8)).shape == (10, 10)
    assert to_gray(rgb).shape == (10, 10)
    assert to_gray(rgba).shape == (10, 10)


def test_binarize_puts_strokes_in_white() -> None:
    light_bg = np.full((32, 32), 240, dtype=np.uint8)
    light_bg[10:20, 10:20] = 20
    binary = binarize(light_bg)
    assert binary[15, 15] == 255
    assert binary[0, 0] == 0


def test_preprocess_path_unicode(tmp_path: Path) -> None:
    image = synthetic_glyph()
    path = tmp_path / "carácter_一.png"
    cv2.imencode(".png", image)[1].tofile(path)
    result = preprocess_path(path)
    assert result.shape == (64, 64)
    assert result.dtype == np.uint8


def test_config_vocabulary() -> None:
    assert len(config.CLASSES) == 20
    assert len(set(config.CLASSES)) == 20
    assert len(config.MEANING) == len(config.PINYIN) == len(config.TRANSLATION) == 20
    assert config.CLASS_INFO["人"] == {
        "meaning": "Persona",
        "pinyin": "rén",
        "translation": "person",
    }
    assert config.SAMPLES_PER_CLASS == 200


def test_splits_disjoint_if_present() -> None:
    paths = {
        name: config.PRINTED_SPLITS_DIR / f"{name}.csv"
        for name in ("train", "val", "test")
    }
    if not all(path.exists() for path in paths.values()):
        pytest.skip("Splits aún no generados")

    parts = {name: pd.read_csv(path) for name, path in paths.items()}
    groups = {name: set(part["group_id"]) for name, part in parts.items()}
    assert not (groups["train"] & groups["val"])
    assert not (groups["train"] & groups["test"])
    assert not (groups["val"] & groups["test"])
    assert all(len(part) > 0 for part in parts.values())
