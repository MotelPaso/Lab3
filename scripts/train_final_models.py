#!/usr/bin/env python3
"""Entrena y guarda los tres modelos finales para la app.

Modelos:
- ``printed``: solo dataset impreso.
- ``handwritten``: solo CASIA-HWDB.
- ``combined``: impreso + CASIA con ponderación de fuentes (modelo por defecto).

Cada modelo se guarda en ``artifacts/models/<nombre>/`` (scaler, PCA, clasificador
y ``config.json``) junto con ``metrics.json`` (val/test).

Uso:
    .venv/bin/python scripts/train_final_models.py
    .venv/bin/python scripts/train_final_models.py --only combined
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import config  # noqa: E402
from src.dataset import build_feature_matrix, load_split, sample_weights  # noqa: E402
from src.evaluate import (  # noqa: E402
    evaluate_predictions,
    validation_confidence_cutoff,
)
from src.inference import MODEL_DIRS  # noqa: E402
from src.train import fit_model, model_size_kb  # noqa: E402

DEFAULTS = {
    "printed": {"splits": config.PRINTED_SPLITS_DIR, "weights": "none"},
    "handwritten": {"splits": config.CASIA_SPLITS_DIR, "weights": "none"},
    "combined": {"splits": config.COMBINED_SPLITS_DIR, "weights": "source_balanced"},
}


def load_features(splits_dir: Path, representation: str, split: str):
    meta = load_split(splits_dir / f"{split}.csv")
    X, y, _ = build_feature_matrix(
        meta, representation, cache_name=f"{splits_dir.name}_{split}_{representation}"
    )
    return meta, X, y


def train_one(
    name: str,
    *,
    representation: str,
    pca_k: int | None,
    classifier: str,
    probability: bool,
) -> dict:
    spec = DEFAULTS[name]
    print(f"\n=== Modelo {name} ({representation}, PCA={pca_k}, {classifier}) ===", flush=True)

    train_meta, X_train, y_train = load_features(spec["splits"], representation, "train")
    val_meta, X_val, y_val = load_features(spec["splits"], representation, "val")
    test_meta, X_test, y_test = load_features(spec["splits"], representation, "test")
    print(
        f"train={len(y_train)} val={len(y_val)} test={len(y_test)} "
        f"features={X_train.shape[1]}",
        flush=True,
    )

    weights = sample_weights(train_meta, spec["weights"])
    model, fit_info = fit_model(
        X_train,
        y_train,
        representation=representation,
        classifier=classifier,
        pca_k=pca_k,
        sample_weight=weights,
        probability=probability,
    )
    model.meta = {
        "name": name,
        "weights": spec["weights"],
        "dataset": spec["splits"].name,
    }

    metrics: dict = {"fit": fit_info, "accuracy": {}, "macro_f1": {}, "per_class": {}}
    confidence_cutoff = None
    for split, X, y in (("val", X_val, y_val), ("test", X_test, y_test)):
        scores = model.predict_proba(X)
        predictions = model.predict(X)
        result = evaluate_predictions(y, predictions, scores=scores)
        if split == "val":
            ranked_predictions = (
                np.asarray(model.classes)[np.argmax(scores, axis=1)]
                if scores is not None
                else predictions
            )
            confidence_cutoff = validation_confidence_cutoff(
                y,
                ranked_predictions,
                scores,
                retained_correct_fraction=0.95,
            )
        metrics["accuracy"][split] = round(result["accuracy"], 4)
        metrics["macro_f1"][split] = round(result["macro_f1"], 4)
        metrics["top3_accuracy"] = metrics.get("top3_accuracy", {})
        metrics["top3_accuracy"][split] = result["top3_accuracy"]
        metrics["per_class"][split] = result["per_class"].to_dict(orient="records")
        print(
            f"  {split:4s}: acc={result['accuracy']:.4f} "
            f"macro_f1={result['macro_f1']:.4f}",
            flush=True,
        )

    model.meta["validation_confidence_cutoff"] = confidence_cutoff
    score_method = (
        "estimator predict_proba scores"
        if hasattr(model.estimator, "predict_proba")
        else "softmax-normalized decision_function scores"
    )
    model.meta["confidence_cutoff_method"] = (
        f"5th percentile of highest {score_method} among correctly ranked "
        "validation examples"
    )
    metrics["confidence_rejection"] = {
        "cutoff": confidence_cutoff,
        "method": model.meta["confidence_cutoff_method"],
        "correct_validation_fraction_retained": 0.95,
        "is_out_of_distribution_detector": False,
    }

    directory = MODEL_DIRS[name]
    model.save(directory)
    metrics["model_kb"] = model_size_kb(model)
    metrics["explained_variance"] = fit_info["explained_variance"]
    metrics["n_components"] = fit_info["n_components"]
    with open(directory / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2, default=float)
    print(f"  guardado en {directory} ({metrics['model_kb']} KB)", flush=True)
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        choices=sorted(DEFAULTS),
        default=None,
        help="Entrena solo un modelo (por defecto: los tres).",
    )
    parser.add_argument("--representation", default="hog", choices=["hog", "pixels"])
    parser.add_argument("--pca-k", type=int, default=64)
    parser.add_argument("--no-pca", action="store_true", help="Desactiva PCA.")
    parser.add_argument("--classifier", default="svm")
    parser.add_argument(
        "--no-probability",
        action="store_true",
        help="Opción conservada por compatibilidad; SVM usa scores de decisión.",
    )
    args = parser.parse_args()

    names = [args.only] if args.only else ["printed", "handwritten", "combined"]
    pca_k = None if args.no_pca else args.pca_k

    summary: dict = {}
    for name in names:
        summary[name] = train_one(
            name,
            representation=args.representation,
            pca_k=pca_k,
            classifier=args.classifier,
            probability=not args.no_probability,
        )

    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.ARTIFACTS_DIR / "models" / "comparison.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, default=float)
    print(f"\nComparación: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
