"""Métricas, matriz de confusión y análisis de errores."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    top_k_accuracy_score,
)

from src import config

__all__ = [
    "evaluate_predictions",
    "per_class_table",
    "top_confusions",
    "confusion_dataframe",
    "validation_confidence_cutoff",
]


def _top_k(y_true: np.ndarray, scores: np.ndarray | None, k: int = 3) -> float | None:
    if scores is None or len(np.unique(y_true)) < k:
        return None
    try:
        return float(top_k_accuracy_score(y_true, scores, k=k, labels=np.arange(len(config.CLASSES))))
    except ValueError:
        return None


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    scores: np.ndarray | None = None,
) -> dict:
    """Calcula métricas globales y por clase."""
    labels = np.arange(len(config.CLASSES))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    per_class = pd.DataFrame(
        {
            "class_id": labels,
            "label": [config.ID_TO_CLASS[i] for i in labels],
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "accuracy": [
                float(np.mean(y_pred[y_true == i] == i)) if (y_true == i).any() else 0.0
                for i in labels
            ],
        }
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "top3_accuracy": _top_k(y_true, scores, k=3),
        "n_samples": int(len(y_true)),
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def per_class_table(result: dict) -> pd.DataFrame:
    """Tabla por clase ordenada de peor a mejor accuracy."""
    table = result["per_class"].copy()
    return table.sort_values(["accuracy", "support"], ascending=[True, False])


def confusion_dataframe(cm: np.ndarray) -> pd.DataFrame:
    labels = config.CLASSES
    return pd.DataFrame(cm, index=labels, columns=labels)


def top_confusions(cm: np.ndarray, n: int = 10) -> pd.DataFrame:
    """Pares (real, predicho) más confundidos, sin la diagonal."""
    rows = []
    for i in range(cm.shape[0]):
        total = cm[i].sum()
        for j in range(cm.shape[1]):
            if i == j or cm[i, j] == 0:
                continue
            rows.append(
                {
                    "true": config.ID_TO_CLASS[i],
                    "predicted": config.ID_TO_CLASS[j],
                    "count": int(cm[i, j]),
                    "rate": float(cm[i, j] / total) if total else 0.0,
                }
            )
    if not rows:
        return pd.DataFrame(columns=["true", "predicted", "count", "rate"])
    return (
        pd.DataFrame(rows)
        .sort_values(["count", "rate"], ascending=False)
        .head(n)
        .reset_index(drop=True)
    )


def validation_confidence_cutoff(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray | None,
    *,
    retained_correct_fraction: float = 0.95,
) -> float | None:
    """Derive a low-score warning threshold from correctly classified validation rows.

    The returned quantile is a heuristic for detecting low confidence among
    known validation examples; it is not an out-of-distribution detector.
    """
    if not 0.0 <= retained_correct_fraction <= 1.0:
        raise ValueError("retained_correct_fraction must be between 0 and 1")
    if scores is None:
        return None

    truth = np.asarray(y_true)
    predictions = np.asarray(y_pred)
    values = np.asarray(scores)
    if values.ndim != 2 or len(truth) != len(predictions) or len(truth) != len(values):
        raise ValueError("Validation labels, predictions, and scores must align")
    correct_scores = values.max(axis=1)[truth == predictions]
    if correct_scores.size == 0:
        return None
    quantile = 1.0 - retained_correct_fraction
    return float(np.quantile(correct_scores, quantile))
