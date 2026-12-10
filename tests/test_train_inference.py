"""Tests de entrenamiento, serialización e inferencia."""

from __future__ import annotations

import numpy as np
import pytest

from src import config
from src.inference import decode_image_bytes
from src.train import TrainedModel, build_classifier, fit_model


@pytest.fixture()
def synthetic() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    n_classes = 4
    n_per_class = 25
    X = rng.normal(size=(n_classes * n_per_class, 20)).astype(np.float32)
    y = np.repeat(np.arange(n_classes), n_per_class)
    # Separar ligeramente los grupos para que el modelo aprenda algo.
    X += y[:, None] * 1.5
    return X[:80], y[:80], X[80:], y[80:]


def test_fit_model_predicts(synthetic):
    X_train, y_train, X_test, y_test = synthetic
    model, info = fit_model(
        X_train, y_train, representation="hog", classifier="logreg", pca_k=None
    )
    assert info["n_samples"] == len(y_train)
    predictions = model.predict(X_test)
    assert predictions.shape == y_test.shape
    assert set(np.unique(predictions)) <= set(np.unique(y_train))
    assert model.predict_proba(X_test).shape == (len(y_test), len(np.unique(y_train)))


def test_fit_model_with_pca(synthetic):
    X_train, y_train, _, _ = synthetic
    model, info = fit_model(
        X_train, y_train, representation="hog", classifier="knn", pca_k=8
    )
    assert model.pca is not None
    assert info["n_components"] == 8
    assert 0.0 < model.explained_variance() <= 1.0


def test_save_and_load_roundtrip(tmp_path, synthetic):
    X_train, y_train, X_test, _ = synthetic
    model, _ = fit_model(
        X_train, y_train, representation="pixels", classifier="logreg", pca_k=6
    )
    model.meta = {"name": "test"}
    model.save(tmp_path)
    restored = TrainedModel.load(tmp_path)
    assert restored.representation == "pixels"
    assert restored.pca_k == 6
    assert restored.meta["name"] == "test"
    assert np.array_equal(model.predict(X_test), restored.predict(X_test))


def test_build_classifier_unknown():
    with pytest.raises(ValueError):
        build_classifier("xgboost")


def test_decode_image_bytes_roundtrip():
    import cv2

    image = np.full((32, 32), 200, dtype=np.uint8)
    ok, buffer = cv2.imencode(".png", image)
    assert ok
    decoded = decode_image_bytes(buffer.tobytes())
    assert decoded.shape == image.shape
    assert int(decoded.mean()) == 200


def test_decode_image_bytes_invalid():
    with pytest.raises(ValueError):
        decode_image_bytes(b"no soy una imagen")
