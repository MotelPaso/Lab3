"""Entrenamiento de clasificadores clásicos con escalado y PCA opcional."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src import config

__all__ = [
    "CLASSIFIERS",
    "TrainedModel",
    "build_classifier",
    "fit_model",
    "model_size_kb",
]

CLASSIFIERS = ("svm", "knn", "logreg", "rf")


def build_classifier(name: str, *, probability: bool = False, seed: int = config.SEED):
    """Crea un clasificador por nombre con hiperparámetros razonables."""
    if name == "svm":
        # En sklearn >= 1.9 ``probability=True`` está deprecado y es lento;
        # las confidencias se obtienen con softmax sobre ``decision_function``.
        return SVC(
            C=10.0,
            gamma="scale",
            kernel="rbf",
            random_state=seed,
        )
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1)
    if name == "logreg":
        return LogisticRegression(max_iter=2000, random_state=seed)
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=300, n_jobs=-1, random_state=seed
        )
    raise ValueError(f"Clasificador no soportado: {name!r}")


@dataclass
class TrainedModel:
    """Modelo serializable: scaler -> PCA opcional -> clasificador."""

    representation: str
    classifier: str
    classes: list[str]
    scaler: StandardScaler
    pca: PCA | None
    estimator: object
    pca_k: int | None = None
    preprocess: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    # -- transformación -----------------------------------------------------
    def transform(self, X: np.ndarray) -> np.ndarray:
        scaled = self.scaler.transform(X)
        if self.pca is not None:
            return self.pca.transform(scaled)
        return scaled

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.estimator.predict(self.transform(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray | None:
        if hasattr(self.estimator, "predict_proba"):
            return self.estimator.predict_proba(self.transform(X))
        if hasattr(self.estimator, "decision_function"):
            scores = self.estimator.decision_function(self.transform(X))
            if scores.ndim == 1:
                scores = np.column_stack([-scores, scores])
            scores = scores - scores.max(axis=1, keepdims=True)
            exp = np.exp(scores)
            return exp / exp.sum(axis=1, keepdims=True)
        return None

    def explained_variance(self) -> float | None:
        if self.pca is None:
            return None
        return float(self.pca.explained_variance_ratio_.sum())

    # -- persistencia -------------------------------------------------------
    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.scaler, directory / "scaler.joblib")
        if self.pca is not None:
            joblib.dump(self.pca, directory / "pca.joblib")
        elif (directory / "pca.joblib").exists():
            (directory / "pca.joblib").unlink()
        joblib.dump(self.estimator, directory / "model.joblib")
        payload = {
            "representation": self.representation,
            "classifier": self.classifier,
            "classes": self.classes,
            "pca_k": self.pca_k,
            "preprocess": self.preprocess,
            "meta": self.meta,
        }
        with open(directory / "config.json", "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        return directory

    @classmethod
    def load(cls, directory: str | Path) -> "TrainedModel":
        directory = Path(directory)
        with open(directory / "config.json", encoding="utf-8") as handle:
            payload = json.load(handle)
        scaler = joblib.load(directory / "scaler.joblib")
        pca_file = directory / "pca.joblib"
        pca = joblib.load(pca_file) if pca_file.exists() else None
        estimator = joblib.load(directory / "model.joblib")
        return cls(
            representation=payload["representation"],
            classifier=payload["classifier"],
            classes=payload["classes"],
            scaler=scaler,
            pca=pca,
            estimator=estimator,
            pca_k=payload.get("pca_k"),
            preprocess=payload.get("preprocess", {}),
            meta=payload.get("meta", {}),
        )


def fit_model(
    X: np.ndarray,
    y: np.ndarray,
    *,
    representation: str,
    classifier: str,
    pca_k: int | None = None,
    preprocess: dict | None = None,
    sample_weight: np.ndarray | None = None,
    probability: bool = False,
    seed: int = config.SEED,
) -> tuple[TrainedModel, dict]:
    """Entrena scaler + PCA + clasificador y devuelve el modelo y métricas de ajuste."""
    started = time.time()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = None
    X_model = X_scaled
    if pca_k is not None:
        max_components = min(X_scaled.shape[0] - 1, X_scaled.shape[1])
        components = int(min(pca_k, max_components))
        pca = PCA(
            n_components=components,
            svd_solver="randomized",
            random_state=seed,
            iterated_power=4,
        )
        X_model = pca.fit_transform(X_scaled)

    estimator = build_classifier(classifier, probability=probability, seed=seed)
    fit_kwargs = {}
    if sample_weight is not None and classifier in {"svm", "logreg", "rf"}:
        fit_kwargs["sample_weight"] = sample_weight
    estimator.fit(X_model, y, **fit_kwargs)

    train_seconds = time.time() - started
    model = TrainedModel(
        representation=representation,
        classifier=classifier,
        classes=list(config.CLASSES),
        scaler=scaler,
        pca=pca,
        estimator=estimator,
        pca_k=(components if pca is not None else None),
        preprocess=preprocess or {},
    )
    info = {
        "train_seconds": round(train_seconds, 3),
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_components": int(X_model.shape[1]),
        "explained_variance": model.explained_variance(),
    }
    return model, info


def model_size_kb(model: TrainedModel) -> float:
    """Tamaño aproximado del modelo serializado (sin escribir en disco)."""
    import io

    buffer = io.BytesIO()
    joblib.dump(
        {"scaler": model.scaler, "pca": model.pca, "estimator": model.estimator},
        buffer,
        compress=3,
    )
    return round(buffer.tell() / 1024.0, 1)
