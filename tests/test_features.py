"""Tests de las representaciones (píxeles y HOG)."""

from __future__ import annotations

import numpy as np
import pytest

from src.features import extract_features, hog_features, pixel_features


@pytest.fixture()
def images() -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    return [rng.integers(0, 256, size=(64, 64), dtype=np.uint8) for _ in range(3)]


def test_pixel_features_shape_and_range(images):
    X = pixel_features(images)
    assert X.shape == (3, 64 * 64)
    assert X.dtype == np.float32
    assert X.min() >= 0.0 and X.max() <= 1.0


def test_pixel_features_without_normalize(images):
    X = pixel_features(images, normalize=False)
    assert X.max() > 1.0


def test_hog_features_shape(images):
    X = hog_features(images)
    assert X.shape[0] == 3
    assert X.shape[1] == 7 * 7 * 4 * 9
    assert np.isfinite(X).all()


def test_hog_is_deterministic(images):
    assert np.array_equal(hog_features(images), hog_features(images))


def test_extract_features_dispatch(images):
    assert extract_features(images, "pixels").shape[1] == 4096
    assert extract_features(images, "hog").shape[1] == 1764


def test_extract_features_rejects_unknown(images):
    with pytest.raises(ValueError):
        extract_features(images, "sift")


def test_empty_images_raise():
    with pytest.raises(ValueError):
        pixel_features([])
    with pytest.raises(ValueError):
        hog_features([])
