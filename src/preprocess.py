"""Pipeline de preprocesamiento de caracteres.

Convención de salida: imagen en escala de grises ``uint8`` de ``size x size``
donde el **trazo es 255** y el fondo es 0. Esto estandariza la polaridad de las
imágenes de entrada (claro/oscuro) y sirve tanto para descriptores HOG como
para píxeles crudos.

El pipeline es parametrizable para poder comparar alternativas (experimento E1
del plan): desenfoque, tipo de umbralización y morfología.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

__all__ = [
    "to_gray",
    "binarize",
    "crop_to_content",
    "center_by_mass",
    "preprocess_image",
    "preprocess_path",
]


def to_gray(img: np.ndarray) -> np.ndarray:
    """Convierte una imagen de 2, 3 o 4 canales a gris ``uint8``."""
    if img is None:
        raise ValueError("La imagen es None")
    arr = np.asarray(img)
    if arr.size == 0:
        raise ValueError("La imagen está vacía")

    if arr.ndim == 2:
        gray = arr
    elif arr.ndim == 3:
        channels = arr.shape[2]
        if channels == 1:
            gray = arr[..., 0]
        elif channels == 3:
            gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        elif channels == 4:
            gray = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError(f"Número de canales no soportado: {channels}")
    else:
        raise ValueError(f"Dimensiones no soportadas: {arr.shape}")

    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(gray)


def binarize(
    gray: np.ndarray,
    mode: str = "otsu",
    fixed_threshold: int = 127,
    adaptive_block_size: int = 31,
    adaptive_c: float = 10.0,
) -> np.ndarray:
    """Binariza y deja el trazo en blanco (255) sobre fondo negro (0).

    ``mode`` admite ``otsu`` (base), ``adaptive`` y ``fixed``.
    La auto-inversión asume que el trazo ocupa menos del 50 % de la imagen,
    condición razonable tras el recorte del carácter.
    """
    if mode == "otsu":
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif mode == "adaptive":
        block = int(adaptive_block_size) | 1  # debe ser impar y > 1
        binary = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            max(3, block),
            float(adaptive_c),
        )
    elif mode == "fixed":
        _, binary = cv2.threshold(gray, int(fixed_threshold), 255, cv2.THRESH_BINARY)
    else:
        raise ValueError(f"Modo de umbralización no soportado: {mode!r}")

    # Si el blanco es mayoría, la polaridad está invertida.
    if float(np.count_nonzero(binary)) / binary.size > 0.5:
        binary = cv2.bitwise_not(binary)
    return binary


def _morphology(binary: np.ndarray, morph: str, ksize: int) -> np.ndarray:
    if morph == "none" or ksize <= 0:
        return binary
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    if morph == "open":
        return cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    if morph == "close":
        return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    raise ValueError(f"Operación morfológica no soportada: {morph!r}")


def crop_to_content(binary: np.ndarray, pad_ratio: float = 0.10) -> np.ndarray:
    """Recorta al bounding box del trazo, lo cuadra y agrega padding."""
    ys, xs = np.nonzero(binary)
    if ys.size == 0:
        raise ValueError("No se detectó trazo tras la umbralización")

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = binary[y0:y1, x0:x1]

    height, width = crop.shape
    side = max(height, width)
    square = np.zeros((side, side), dtype=np.uint8)
    top = (side - height) // 2
    left = (side - width) // 2
    square[top : top + height, left : left + width] = crop

    pad = max(1, int(round(side * pad_ratio)))
    return cv2.copyMakeBorder(
        square, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0
    )


def center_by_mass(image: np.ndarray) -> np.ndarray:
    """Desplaza la imagen para que el centro de masa del trazo quede al centro."""
    moments = cv2.moments(image, binaryImage=True)
    if moments["m00"] == 0:
        return image
    cx = moments["m10"] / moments["m00"]
    cy = moments["m01"] / moments["m00"]
    height, width = image.shape[:2]
    shift_x = width / 2.0 - cx
    shift_y = height / 2.0 - cy
    matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def preprocess_image(
    img: np.ndarray,
    size: int = 64,
    *,
    blur_ksize: int | None = None,
    threshold: str = "otsu",
    fixed_threshold: int = 127,
    adaptive_block_size: int = 31,
    adaptive_c: float = 10.0,
    morph: str = "close",
    morph_ksize: int = 3,
    pad_ratio: float = 0.10,
    center: bool = True,
    return_intermediate: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
    """Convierte una imagen de carácter en ``uint8[size, size]``.

    Parámetros
    ----------
    img : np.ndarray
        Imagen de entrada (gris, BGR o BGRA).
    size : int
        Resolución de salida (64 por defecto).
    blur_ksize : int | None
        Tamaño de kernel gaussiano (impar). ``None`` desactiva el desenfoque.
    threshold : {"otsu", "adaptive", "fixed"}
        Estrategia de umbralización (variantes del experimento E1).
    morph : {"none", "open", "close"}
        Operación morfológica de limpieza.
    pad_ratio : float
        Margen relativo alrededor del carácter.
    center : bool
        Centrar por centro de masa.
    return_intermediate : bool
        Si es ``True`` devuelve también un diccionario con las etapas.
    """
    if size <= 0:
        raise ValueError("size debe ser positivo")

    gray = to_gray(img)
    working = gray
    if blur_ksize:
        k = int(blur_ksize) | 1
        working = cv2.GaussianBlur(working, (max(3, k), max(3, k)), 0)

    binary = binarize(
        working,
        mode=threshold,
        fixed_threshold=fixed_threshold,
        adaptive_block_size=adaptive_block_size,
        adaptive_c=adaptive_c,
    )
    cleaned = _morphology(binary, morph, morph_ksize)
    cropped = crop_to_content(cleaned, pad_ratio=pad_ratio)

    interpolation = cv2.INTER_AREA if max(cropped.shape) > size else cv2.INTER_CUBIC
    resized = cv2.resize(cropped, (size, size), interpolation=interpolation)

    centered = resized
    if center:
        centered = center_by_mass(resized)

    result = np.ascontiguousarray(centered, dtype=np.uint8)
    if return_intermediate:
        stages = {
            "gray": gray,
            "binary": binary,
            "cleaned": cleaned,
            "cropped": cropped,
            "resized": resized,
            "centered": result,
        }
        return result, stages
    return result


def preprocess_path(path: str | Path, **kwargs) -> np.ndarray:
    """Carga una imagen desde disco (soporta rutas unicode) y la preprocesa."""
    path = Path(path)
    buffer = np.fromfile(path, dtype=np.uint8)
    if buffer.size == 0:
        raise ValueError(f"No se pudo leer la imagen: {path}")
    image = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Formato de imagen no soportado: {path}")
    return preprocess_image(image, **kwargs)
