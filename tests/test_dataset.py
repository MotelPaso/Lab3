"""Tests de carga de splits, pesos por muestra y caché de características."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.dataset import build_feature_matrix, load_split, sample_weights


def test_sample_weights_none():
    meta = pd.DataFrame({"source": ["printed", "handwritten"]})
    assert sample_weights(meta, "none") is None


def test_sample_weights_source_balanced():
    meta = pd.DataFrame(
        {
            "source": ["printed"] * 30 + ["handwritten"] * 70,
            "class_id": [0] * 50 + [1] * 50,
        }
    )
    weights = sample_weights(meta, "source_balanced")
    assert weights.shape == (100,)
    assert np.isclose(weights.mean(), 1.0)
    printed_total = weights[:30].sum()
    handwritten_total = weights[30:].sum()
    assert np.isclose(printed_total, handwritten_total)
    assert np.isclose(printed_total + handwritten_total, 100.0)


def test_sample_weights_class_balanced():
    meta = pd.DataFrame(
        {
            "source": ["printed"] * 80 + ["handwritten"] * 20,
            "class_id": [0] * 80 + [1] * 20,
        }
    )
    weights = sample_weights(meta, "class_balanced")
    assert np.isclose(weights[meta["class_id"] == 0].sum(), weights[meta["class_id"] == 1].sum())


def test_sample_weights_unknown_strategy():
    meta = pd.DataFrame({"source": ["printed"], "class_id": [0]})
    with pytest.raises(ValueError):
        sample_weights(meta, "magia")


def test_load_split_resolves_paths():
    path = config.PRINTED_SPLITS_DIR / "train.csv"
    if not path.exists():
        pytest.skip("Splits impresos no generados")
    df = load_split(path)
    assert {"path", "label", "class_id", "group_id"}.issubset(df.columns)
    assert all(p.startswith("/") for p in df["abs_path"].head(5))


def test_build_feature_matrix_from_printed(tmp_path, monkeypatch):
    path = config.PRINTED_SPLITS_DIR / "val.csv"
    if not path.exists():
        pytest.skip("Splits impresos no generados")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    meta = load_split(path).head(6)
    X, y, info = build_feature_matrix(meta, "hog", cache_name="pytest_hog")
    assert X.shape[0] == 6
    assert y.shape == (6,)
    assert (tmp_path / "pytest_hog.npz").exists()
    # Segunda llamada: debe usar la caché.
    X2, y2, info2 = build_feature_matrix(meta, "hog", cache_name="pytest_hog")
    assert np.array_equal(X, X2)
    assert info["fingerprint"] == info2["fingerprint"]
