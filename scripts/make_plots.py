#!/usr/bin/env python3
"""Genera figuras del Paso 3 a partir de los experimentos y modelos finales.

Salidas en ``reports/``:
- ``pca_explained_variance.png``: varianza explicada acumulada.
- ``pca_k_sweep.png``: accuracy vs número de componentes.
- ``classifier_comparison.png``: accuracy por clasificador.
- ``domain_comparison.png``: impreso vs manuscrito vs combinado.
- ``confusion_<escenario>.png``: matriz de confusión del mejor modelo.
- ``errors_<escenario>.png``: galería de errores del modelo final.
- ``error_pairs.png``: confusiones más frecuentes.

Uso:
    .venv/bin/python scripts/make_plots.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import config  # noqa: E402
from src.dataset import build_feature_matrix, load_split  # noqa: E402
from src.evaluate import confusion_dataframe, top_confusions  # noqa: E402
from src.features import extract_features  # noqa: E402
from src.inference import MODEL_DIRS, load_recognizer  # noqa: E402
from src.preprocess import preprocess_path  # noqa: E402


def setup_fonts() -> None:
    """Registra una fuente CJK si está disponible; si no, usa IDs de clase."""
    candidates = [
        config.FONT_DIR / "NotoSansCJK-Regular.ttc",
        config.FONT_DIR / "NotoSansCJK-Medium.ttc",
    ]
    for candidate in candidates:
        if not candidate.exists():
            continue
        try:
            font_manager.fontManager.addfont(str(candidate))
            name = font_manager.FontProperties(fname=str(candidate)).get_name()
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return
        except Exception:  # pragma: no cover - depende del sistema
            continue


def class_tick_labels() -> list[str]:
    """Etiquetas para ejes: caracteres si hay fuente CJK, si no ``cNN``."""
    family = plt.rcParams.get("font.family")
    if isinstance(family, list):
        family = family[0] if family else ""
    if family and family.lower().startswith("noto"):
        return list(config.CLASSES)
    return [f"c{i:02d}" for i in range(len(config.CLASSES))]


def experiment_results() -> pd.DataFrame | None:
    path = config.ARTIFACTS_DIR / "experiments.csv"
    if not path.exists():
        print(f"[aviso] No existe {path}; se omiten las figuras de experimentos.")
        return None
    return pd.read_csv(path)


def plot_pca_variance() -> None:
    """Varianza explicada acumulada sobre el split de train combinado."""
    split = config.COMBINED_SPLITS_DIR / "train.csv"
    if not split.exists():
        split = config.PRINTED_SPLITS_DIR / "train.csv"
    if not split.exists():
        print("[aviso] No hay splits para la curva de varianza.")
        return
    meta = load_split(split)
    X, _, _ = build_feature_matrix(
        meta, "hog", cache_name=f"{split.parent.name}_train_hog"
    )
    X = StandardScaler().fit_transform(X)
    n_components = min(200, X.shape[0] - 1, X.shape[1])
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=config.SEED)
    pca.fit(X)
    cumulative = np.cumsum(pca.explained_variance_ratio_)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.arange(1, len(cumulative) + 1), cumulative, color="#2b6cb0")
    ax.axhline(0.95, color="#c53030", linestyle="--", linewidth=1, label="95 %")
    ax.set_xlabel("Componentes principales")
    ax.set_ylabel("Varianza explicada acumulada")
    ax.set_title("PCA sobre características HOG")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = config.REPORTS_DIR / "pca_explained_variance.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  -> {out}")


def plot_pca_sweep(results: pd.DataFrame) -> None:
    part = results[(results["experiment"] == "E2")].copy()
    if part.empty:
        return
    part["pca_k"] = pd.to_numeric(part["pca_k"], errors="coerce")
    part = part.dropna(subset=["pca_k"]).sort_values("pca_k")
    if part.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(part["pca_k"], part["accuracy"], marker="o", color="#2b6cb0")
    ax.set_xlabel("Componentes PCA")
    ax.set_ylabel("Accuracy (test)")
    ax.set_title("Barrido de componentes PCA — impreso")
    ax.set_ylim(max(0.0, part["accuracy"].min() - 0.05), 1.0)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = config.REPORTS_DIR / "pca_k_sweep.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  -> {out}")


def plot_classifier_comparison(results: pd.DataFrame) -> None:
    part = results[results["experiment"] == "E3"]
    if part.empty:
        return
    part = part.sort_values("accuracy", ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(part["classifier"], part["accuracy"], color="#4299e1")
    for x, value in zip(part["classifier"], part["accuracy"]):
        ax.text(x, value + 0.005, f"{value:.3f}", ha="center", fontsize=9)
    ax.set_ylim(max(0.0, part["accuracy"].min() - 0.1), 1.0)
    ax.set_ylabel("Accuracy (test)")
    ax.set_title("Comparación de clasificadores — impreso")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = config.REPORTS_DIR / "classifier_comparison.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  -> {out}")


def plot_domain_comparison(results: pd.DataFrame) -> None:
    part = results[results["experiment"] == "E7"]
    if part.empty:
        return
    order = ["printed", "handwritten", "combined", "cross_p2h", "cross_h2p"]
    part = part.set_index("scenario").reindex(order).dropna(subset=["accuracy"])
    if part.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(part.index, part["accuracy"], color="#38a169")
    for x, value in zip(part.index, part["accuracy"]):
        ax.text(x, value + 0.005, f"{value:.3f}", ha="center", fontsize=9)
    ax.set_ylim(max(0.0, part["accuracy"].min() - 0.1), 1.0)
    ax.set_ylabel("Accuracy (test)")
    ax.set_title("Dentro de dominio vs transferencia")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = config.REPORTS_DIR / "domain_comparison.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  -> {out}")


def _best_confusion(results: pd.DataFrame, scenario: str) -> np.ndarray | None:
    path = config.ARTIFACTS_DIR / "confusion_matrices.npz"
    if not path.exists():
        return None
    part = results[results["scenario"] == scenario].sort_values(
        "accuracy", ascending=False
    )
    if part.empty:
        return None
    config_id = part.iloc[0]["config_id"]
    with np.load(path) as store:
        return store[config_id] if config_id in store.files else None


def plot_confusions(results: pd.DataFrame) -> None:
    labels = class_tick_labels()
    for scenario in ("printed", "handwritten", "combined"):
        cm = _best_confusion(results, scenario)
        if cm is None:
            continue
        df = confusion_dataframe(cm)
        fig, ax = plt.subplots(figsize=(8, 7))
        image = ax.imshow(df.to_numpy(), cmap="Blues")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Predicho")
        ax.set_ylabel("Real")
        ax.set_title(f"Matriz de confusión — {scenario}")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        out = config.REPORTS_DIR / f"confusion_{scenario}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"  -> {out}")

        pairs = top_confusions(cm, n=10)
        if not pairs.empty:
            fig, ax = plt.subplots(figsize=(7, 4))
            names = [f"{row.true}→{row.predicted}" for row in pairs.itertuples()]
            ax.barh(names[::-1], pairs["count"].to_numpy()[::-1], color="#dd6b20")
            ax.set_xlabel("Errores")
            ax.set_title(f"Confusiones más frecuentes — {scenario}")
            fig.tight_layout()
            out = config.REPORTS_DIR / f"error_pairs_{scenario}.png"
            fig.savefig(out, dpi=150)
            plt.close(fig)
            print(f"  -> {out}")


def plot_error_gallery(name: str, n: int = 12) -> None:
    """Galeria de errores del modelo final sobre su split de test."""
    if name not in MODEL_DIRS:
        return
    try:
        recognizer = load_recognizer(name)
    except FileNotFoundError as error:
        print(f"[aviso] {error}")
        return

    splits_dir = {
        "printed": config.PRINTED_SPLITS_DIR,
        "handwritten": config.CASIA_SPLITS_DIR,
        "combined": config.COMBINED_SPLITS_DIR,
    }[name]
    meta = load_split(splits_dir / "test.csv")
    model = recognizer.model

    errors: list[tuple[np.ndarray, str, str]] = []
    for row in meta.itertuples():
        image = preprocess_path(row.abs_path, size=recognizer.size)
        features = extract_features([image], model.representation)
        predicted = int(model.predict(features)[0])
        true_id = int(row.class_id)
        if predicted != true_id:
            errors.append((image, config.ID_TO_CLASS[true_id], config.ID_TO_CLASS[predicted]))
            if len(errors) >= n:
                break
    if not errors:
        print(f"[aviso] El modelo {name} no tiene errores en el test (¡sospechoso!).")
        return

    columns = 6
    rows = int(np.ceil(len(errors) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 1.6, rows * 1.9))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, (image, true_label, predicted_label) in zip(axes, errors):
        ax.imshow(image, cmap="gray")
        ax.set_title(f"real: {true_label}\npred: {predicted_label}", fontsize=9)
        ax.axis("off")
    fig.suptitle(f"Errores del modelo {name} (test)")
    fig.tight_layout()
    out = config.REPORTS_DIR / f"errors_{name}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  -> {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-gallery", action="store_true", help="Omite la galería de errores.")
    args = parser.parse_args()

    setup_fonts()
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    results = experiment_results()
    plot_pca_variance()
    if results is not None and not results.empty:
        plot_pca_sweep(results)
        plot_classifier_comparison(results)
        plot_domain_comparison(results)
        plot_confusions(results)
    if not args.no_gallery:
        for name in ("printed", "handwritten", "combined"):
            plot_error_gallery(name)
    print("\nFiguras generadas.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
