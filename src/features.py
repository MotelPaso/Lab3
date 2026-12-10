"""Extracción de descriptores a partir de imágenes preprocesadas."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from skimage.feature import hog

__all__ = ["pixel_features", "hog_features", "extract_features"]


def pixel_features(images: Iterable[np.ndarray], normalize: bool = True) -> np.ndarray:
    """Aplana las imágenes en un vector de intensidades.

    Devuelve una matriz ``(n_muestras, alto * ancho)`` en ``float32``.
    """
    rows = []
    for image in images:
        vector = np.asarray(image, dtype=np.float32).ravel()
        if normalize:
            vector = vector / 255.0
        rows.append(vector)
    if not rows:
        raise ValueError("No hay imágenes para extraer características")
    return np.vstack(rows)


def hog_features(
    images: Iterable[np.ndarray],
    orientations: int = 9,
    pixels_per_cell: tuple[int, int] = (8, 8),
    cells_per_block: tuple[int, int] = (2, 2),
) -> np.ndarray:
    """Calcula Histogramas de Gradientes Orientados (HOG) por imagen.

    Para imágenes de 64x64 con celdas de 8x8 y bloques de 2x2 el vector
    resultante tiene ``7 * 7 * 4 * 9 = 1764`` dimensiones.
    """
    rows = []
    for image in images:
        descriptor = hog(
            np.asarray(image, dtype=np.float32),
            orientations=orientations,
            pixels_per_cell=pixels_per_cell,
            cells_per_block=cells_per_block,
            block_norm="L2-Hys",
            feature_vector=True,
        )
        rows.append(descriptor.astype(np.float32))
    if not rows:
        raise ValueError("No hay imágenes para extraer características")
    return np.vstack(rows)


def extract_features(images: Iterable[np.ndarray], representation: str) -> np.ndarray:
    """Despacha a la representación solicitada (``pixels`` o ``hog``)."""
    if representation == "pixels":
        return pixel_features(images)
    if representation == "hog":
        return hog_features(images)
    raise ValueError(f"Representación no soportada: {representation!r}")
