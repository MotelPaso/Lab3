"""Inferencia: cargar modelos entrenados y predecir caracteres."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src import config
from src.features import extract_features
from src.preprocess import preprocess_image
from src.train import TrainedModel

__all__ = [
    "Prediction",
    "CharacterRecognizer",
    "load_recognizer",
    "decode_image_bytes",
    "MODEL_DIRS",
]

MODEL_DIRS = {
    "printed": config.ARTIFACTS_DIR / "models" / "printed",
    "handwritten": config.ARTIFACTS_DIR / "models" / "handwritten",
    "combined": config.ARTIFACTS_DIR / "models" / "combined",
}
DEFAULT_MODEL = "combined"


@dataclass
class Prediction:
    label: str
    class_id: int
    confidence: float


def decode_image_bytes(payload: bytes) -> np.ndarray:
    """Decodifica bytes de imagen (PNG/JPG) a un array BGR/gris de OpenCV."""
    buffer = np.frombuffer(payload, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("No se pudo decodificar la imagen")
    return image


class CharacterRecognizer:
    """Envoltorio de inferencia sobre un :class:`TrainedModel`."""

    def __init__(self, model: TrainedModel, *, size: int = config.IMG_SIZE) -> None:
        self.model = model
        self.size = int(model.preprocess.get("size", size))
        self._preprocess_kwargs = {
            key: value for key, value in model.preprocess.items() if key != "size"
        }

    @classmethod
    def from_dir(cls, directory: str | Path) -> "CharacterRecognizer":
        return cls(TrainedModel.load(directory))

    # -- predicción ---------------------------------------------------------
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Aplica el preprocesado del modelo a una imagen cruda."""
        return preprocess_image(image, size=self.size, **self._preprocess_kwargs)

    def preprocess_with_stages(
        self, image: np.ndarray
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Preprocesa la imagen y devuelve también las etapas intermedias."""
        result = preprocess_image(
            image,
            size=self.size,
            return_intermediate=True,
            **self._preprocess_kwargs,
        )
        if not isinstance(result, tuple):
            raise RuntimeError("Preprocessing did not return intermediate stages")
        return result

    def predict_array(
        self, image: np.ndarray, *, top_k: int = 3
    ) -> list[Prediction]:
        """Predice sobre una imagen cruda (cualquier tamaño/canales)."""
        processed = self.preprocess(image)
        features = extract_features([processed], self.model.representation)
        scores = self.model.predict_proba(features)
        if scores is None:
            predicted = int(self.model.predict(features)[0])
            return [Prediction(config.ID_TO_CLASS[predicted], predicted, 1.0)]
        order = np.argsort(scores[0])[::-1][:top_k]
        return [
            Prediction(config.ID_TO_CLASS[int(idx)], int(idx), float(scores[0][idx]))
            for idx in order
        ]

    def predict_bytes(self, payload: bytes, *, top_k: int = 3) -> list[Prediction]:
        return self.predict_array(decode_image_bytes(payload), top_k=top_k)

    def predict_path(self, path: str | Path, *, top_k: int = 3) -> list[Prediction]:
        """Lee una ruta (soporta nombres con caracteres chinos)."""
        data = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"No se pudo leer la imagen: {path}")
        return self.predict_array(image, top_k=top_k)

    # -- metadatos ----------------------------------------------------------
    @property
    def name(self) -> str:
        return str(self.model.meta.get("name", self.model.classifier))


def load_recognizer(name: str = DEFAULT_MODEL) -> CharacterRecognizer:
    """Carga el modelo ``printed``, ``handwritten`` o ``combined``."""
    if name not in MODEL_DIRS:
        raise KeyError(f"Modelo desconocido: {name!r}. Opciones: {sorted(MODEL_DIRS)}")
    directory = MODEL_DIRS[name]
    if not (directory / "config.json").exists():
        raise FileNotFoundError(
            f"No existe el modelo {name!r} en {directory}. "
            "Ejecuta scripts/train_final_models.py"
        )
    return CharacterRecognizer.from_dir(directory)
