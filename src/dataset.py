"""Carga de datasets, preprocesamiento y matrices de características."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.features import extract_features
from src.preprocess import preprocess_path

__all__ = [
    "DatasetSplit",
    "load_split",
    "preprocess_dataframe",
    "build_feature_matrix",
    "cache_path",
    "sample_weights",
]


@dataclass
class DatasetSplit:
    """Contenedor de un split listo para entrenamiento/evaluación."""

    X: np.ndarray
    y: np.ndarray
    meta: pd.DataFrame
    representation: str
    preprocess: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])


def load_split(path: str | Path) -> pd.DataFrame:
    """Lee un CSV de split y valida sus columnas mínimas."""
    df = pd.read_csv(path, dtype={"label": str})
    required = {"path", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas en {path}: {sorted(missing)}")
    if df.empty:
        raise ValueError(f"El split está vacío: {path}")
    # Resolver rutas relativas al proyecto.
    df["abs_path"] = df["path"].map(
        lambda p: str((config.PROJECT_ROOT / p) if not Path(p).is_absolute() else Path(p))
    )
    return df


def cache_path(name: str) -> Path:
    return config.CACHE_DIR / f"{name}.npz"


def sample_weights(
    meta: pd.DataFrame, strategy: str = "source_balanced"
) -> np.ndarray | None:
    """Pesos por muestra para compensar el desbalance entre fuentes/clases.

    - ``none``: todos pesan lo mismo (``None``).
    - ``source_balanced``: cada fuente aporta el mismo peso total (impreso y
      manuscrito cuentan 50 % cada uno, sin descartar muestras).
    - ``class_balanced``: cada clase aporta el mismo peso total.
    - ``source_class_balanced``: media de las dos anteriores.
    """
    if strategy == "none":
        return None
    if "source" not in meta:
        return None
    if strategy not in (
        "source_balanced",
        "class_balanced",
        "source_class_balanced",
    ):
        raise ValueError(f"Estrategia de pesos no soportada: {strategy!r}")
    if "source" not in meta:
        return None
    n = len(meta)
    if n == 0:
        return None

    weights = np.zeros(n, dtype=np.float64)
    if strategy in ("source_balanced", "source_class_balanced"):
        source_counts = meta["source"].value_counts()
        weights += meta["source"].map(lambda s: 0.5 / source_counts[s]).to_numpy()

    if strategy in ("class_balanced", "source_class_balanced"):
        class_counts = meta["class_id"].value_counts() if "class_id" in meta else None
        if class_counts is not None:
            class_part = meta["class_id"].map(lambda c: 1.0 / class_counts[c]).to_numpy()
        else:
            label_counts = meta["label"].value_counts()
            class_part = meta["label"].map(lambda l: 1.0 / label_counts[l]).to_numpy()
        class_part = class_part / class_part.sum()
        if strategy == "source_class_balanced":
            class_part = class_part / 2.0
        weights += class_part

    # Normalizar a media 1 para no alterar la escala del regularizador.
    return (weights / weights.mean()).astype(np.float64)


def _fingerprint(meta: pd.DataFrame, preprocess: dict, representation: str, size: int) -> str:
    payload = {
        "paths": meta["path"].tolist(),
        "labels": meta["label"].tolist(),
        "preprocess": preprocess,
        "representation": representation,
        "size": size,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:12]


def preprocess_dataframe(
    meta: pd.DataFrame,
    *,
    size: int = config.IMG_SIZE,
    preprocess: dict | None = None,
) -> np.ndarray:
    """Preprocesa todas las imágenes de un DataFrame y devuelve un array NxSxS."""
    preprocess = preprocess or {}
    images = [
        preprocess_path(path, size=size, **preprocess) for path in meta["abs_path"]
    ]
    return np.stack(images)


def build_feature_matrix(
    meta: pd.DataFrame,
    representation: str,
    *,
    size: int = config.IMG_SIZE,
    preprocess: dict | None = None,
    cache_name: str | None = None,
    force: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Construye (o carga de caché) la matriz de características de un split.

    Devuelve ``(X, y, info)`` donde ``info`` incluye la ruta de caché y el
    fingerprint de la configuración usada.
    """
    preprocess = preprocess or {}
    fingerprint = _fingerprint(meta, preprocess, representation, size)
    name = cache_name or f"{representation}_{fingerprint}"
    path = cache_path(name)

    if path.exists() and not force:
        cached = np.load(path, allow_pickle=False)
        if str(cached["fingerprint"]) == fingerprint:
            return cached["X"], cached["y"], {"cache": str(path), "fingerprint": fingerprint}

    images = preprocess_dataframe(meta, size=size, preprocess=preprocess)
    X = extract_features(images, representation)
    y = meta["class_id"].to_numpy(dtype=np.int64) if "class_id" in meta else np.array(
        [config.CLASS_TO_ID[label] for label in meta["label"]], dtype=np.int64
    )

    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        X=X,
        y=y,
        fingerprint=np.array(fingerprint),
    )
    return X, y, {"cache": str(path), "fingerprint": fingerprint}
