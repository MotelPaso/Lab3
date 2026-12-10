#!/usr/bin/env python3
"""Ejecuta el plan de experimentos E0–E7 del Paso 3.

Escenarios:
- ``printed``: impreso → impreso.
- ``handwritten``: CASIA → CASIA.
- ``combined``: impreso+CASIA → impreso+CASIA (con ponderación de fuentes).
- ``cross_p2h``: impreso → manuscrito.
- ``cross_h2p``: manuscrito → impreso.

Cada configuración entrena ``StandardScaler -> PCA(opcional) -> clasificador``
y evalúa sobre el split de test del escenario. Los resultados se acumulan en
``artifacts/experiments.csv`` y las matrices de confusión en
``artifacts/confusion_matrices.npz``.

Uso:
    .venv/bin/python scripts/run_experiments.py --quick
    .venv/bin/python scripts/run_experiments.py
    .venv/bin/python scripts/run_experiments.py --only E2,E3
    .venv/bin/python scripts/run_experiments.py --scenario handwritten
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import config  # noqa: E402
from src.dataset import build_feature_matrix, load_split, sample_weights  # noqa: E402
from src.evaluate import evaluate_predictions  # noqa: E402
from src.train import fit_model, model_size_kb  # noqa: E402

EXPERIMENTS_CSV = config.ARTIFACTS_DIR / "experiments.csv"
CONFUSIONS_NPZ = config.ARTIFACTS_DIR / "confusion_matrices.npz"
SUMMARY_JSON = config.ARTIFACTS_DIR / "experiments_summary.json"

SPLIT_DIRS = {
    "printed": config.PRINTED_SPLITS_DIR,
    "handwritten": config.CASIA_SPLITS_DIR,
    "combined": config.COMBINED_SPLITS_DIR,
}


@dataclass(frozen=True)
class Scenario:
    name: str
    train_dir: Path
    test_dir: Path
    weight_strategy: str = "none"


SCENARIOS: dict[str, Scenario] = {
    "printed": Scenario("printed", config.PRINTED_SPLITS_DIR, config.PRINTED_SPLITS_DIR),
    "handwritten": Scenario("handwritten", config.CASIA_SPLITS_DIR, config.CASIA_SPLITS_DIR),
    "combined": Scenario("combined", config.COMBINED_SPLITS_DIR, config.COMBINED_SPLITS_DIR),
    "cross_p2h": Scenario("cross_p2h", config.PRINTED_SPLITS_DIR, config.CASIA_SPLITS_DIR),
    "cross_h2p": Scenario("cross_h2p", config.CASIA_SPLITS_DIR, config.PRINTED_SPLITS_DIR),
}


@dataclass(frozen=True)
class Config:
    """Una configuración experimental concreta."""

    experiment: str
    scenario: str
    representation: str
    pca_k: int | None
    classifier: str
    weights: str = "none"

    @property
    def key(self) -> tuple:
        return (
            self.experiment,
            self.scenario,
            self.representation,
            self.pca_k,
            self.classifier,
            self.weights,
        )

    @property
    def config_id(self) -> str:
        pca = "full" if self.pca_k is None else f"pca{self.pca_k}"
        weight = "" if self.weights in ("none", "") else f"_{self.weights}"
        return f"{self.experiment}_{self.scenario}_{self.representation}_{pca}_{self.classifier}{weight}"


def experiment_configs(quick: bool = False) -> list[Config]:
    """Define las configuraciones de E0–E7, sin duplicados."""
    configs: list[Config] = []

    def add(*items: Config) -> None:
        configs.extend(items)

    # E0 — línea base mínima: píxeles crudos + SVM, impreso.
    add(Config("E0", "printed", "pixels", None, "svm"))

    # E1 — comparación de representaciones, impreso.
    add(
        Config("E1", "printed", "pixels", None, "svm"),
        Config("E1", "printed", "hog", None, "svm"),
    )

    # E2 — barrido de componentes PCA sobre HOG, impreso.
    ks = (32, 64) if quick else (16, 32, 64, 128, 256)
    add(*[Config("E2", "printed", "hog", k, "svm") for k in ks])

    # E3 — clasificadores con la mejor representación reducida, impreso.
    best_k = 64
    add(*[Config("E3", "printed", "hog", best_k, clf) for clf in ("svm", "knn", "logreg", "rf")])

    # E4 — dentro de dominio manuscrito.
    hw_ks = (64,) if quick else (None, 64, 128)
    add(*[Config("E4", "handwritten", "hog", k, "svm") for k in hw_ks])
    add(Config("E4", "handwritten", "hog", best_k, "knn"))

    # E5 — transferencia entre dominios (sin reentrenar vocabulario).
    add(
        Config("E5", "cross_p2h", "hog", best_k, "svm"),
        Config("E5", "cross_h2p", "hog", best_k, "svm"),
    )

    # E6 — combinado con y sin ponderación de fuentes.
    weights = ("none",) if quick else ("none", "source_balanced", "class_balanced")
    add(*[Config("E6", "combined", "hog", best_k, "svm", w) for w in weights])
    add(Config("E6", "combined", "hog", best_k, "logreg", "source_balanced"))

    # E7 — comparación final: mejor configuración por escenario.
    add(
        Config("E7", "printed", "hog", best_k, "svm"),
        Config("E7", "handwritten", "hog", best_k, "svm"),
        Config("E7", "combined", "hog", best_k, "svm", "source_balanced"),
    )

    # Deduplicar conservando el primer experimento que propuso la config.
    seen: set[tuple] = set()
    unique: list[Config] = []
    for cfg in configs:
        if cfg.key in seen:
            continue
        seen.add(cfg.key)
        unique.append(cfg)
    return unique


def load_scenario_data(
    scenario: Scenario,
    representation: str,
    *,
    force: bool = False,
) -> dict:
    """Carga y cachea las matrices de características de train/test."""
    cache = {}
    for role in ("train", "test"):
        directory = scenario.train_dir if role == "train" else scenario.test_dir
        csv_path = directory / f"{role}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Falta {csv_path}. Ejecuta scripts/make_splits.py"
            )
        meta = load_split(csv_path)
        split_name = f"{directory.name}_{role}_{representation}"
        X, y, info = build_feature_matrix(
            meta,
            representation,
            cache_name=split_name,
            force=force,
        )
        cache[role] = {"meta": meta, "X": X, "y": y, "info": info}
    return cache


def run_config(cfg: Config, data: dict) -> tuple[dict, np.ndarray]:
    """Entrena y evalúa una configuración; devuelve la fila de resultados y la CM."""
    train, test = data["train"], data["test"]
    weights = sample_weights(train["meta"], cfg.weights)
    started = time.time()
    model, fit_info = fit_model(
        train["X"],
        train["y"],
        representation=cfg.representation,
        classifier=cfg.classifier,
        pca_k=cfg.pca_k,
        sample_weight=weights,
        probability=False,
    )
    scores = model.predict_proba(test["X"])
    predictions = model.predict(test["X"])
    metrics = evaluate_predictions(test["y"], predictions, scores=scores)
    elapsed = time.time() - started

    row = {
        "experiment": cfg.experiment,
        "config_id": cfg.config_id,
        "scenario": cfg.scenario,
        "representation": cfg.representation,
        "pca_k": cfg.pca_k,
        "classifier": cfg.classifier,
        "weights": cfg.weights,
        "n_train": int(train["X"].shape[0]),
        "n_test": int(test["X"].shape[0]),
        "n_features": int(train["X"].shape[1]),
        "n_components": fit_info["n_components"],
        "explained_variance": fit_info["explained_variance"],
        "train_seconds": round(fit_info["train_seconds"], 3),
        "eval_seconds": round(elapsed - fit_info["train_seconds"], 3),
        "total_seconds": round(elapsed, 3),
        "model_kb": model_size_kb(model),
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "top3_accuracy": metrics["top3_accuracy"],
        "timestamp": pd.Timestamp.now().isoformat(timespec="seconds"),
    }
    return row, metrics["confusion_matrix"]


def append_results(rows: list[dict], confusions: dict[str, np.ndarray]) -> pd.DataFrame:
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)
    if EXPERIMENTS_CSV.exists():
        old = pd.read_csv(EXPERIMENTS_CSV)
        new = pd.concat([old, new], ignore_index=True)
        new = new.drop_duplicates(subset=["config_id"], keep="last")
    new.to_csv(EXPERIMENTS_CSV, index=False, encoding="utf-8")

    if confusions:
        existing: dict[str, np.ndarray] = {}
        if CONFUSIONS_NPZ.exists():
            with np.load(CONFUSIONS_NPZ) as store:
                existing = {key: store[key] for key in store.files}
        existing.update(confusions)
        np.savez_compressed(CONFUSIONS_NPZ, **existing)
    return new


def write_summary(results: pd.DataFrame) -> None:
    """Resumen por escenario con la mejor configuración."""
    summary = {"best_per_scenario": {}, "best_per_experiment": {}}
    for scenario, part in results.groupby("scenario"):
        best = part.sort_values("accuracy", ascending=False).iloc[0]
        summary["best_per_scenario"][scenario] = {
            "config_id": best["config_id"],
            "accuracy": float(best["accuracy"]),
            "macro_f1": float(best["macro_f1"]),
            "representation": best["representation"],
            "pca_k": None if pd.isna(best["pca_k"]) else int(best["pca_k"]),
            "classifier": best["classifier"],
            "weights": best["weights"],
        }
    for experiment, part in results.groupby("experiment"):
        best = part.sort_values("accuracy", ascending=False).iloc[0]
        summary["best_per_experiment"][experiment] = {
            "config_id": best["config_id"],
            "scenario": best["scenario"],
            "accuracy": float(best["accuracy"]),
            "macro_f1": float(best["macro_f1"]),
        }
    with open(SUMMARY_JSON, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Grilla reducida para pruebas.")
    parser.add_argument(
        "--only",
        default=None,
        help="Lista de experimentos a ejecutar, p. ej. ``E2,E3``.",
    )
    parser.add_argument(
        "--scenario",
        default=None,
        choices=sorted(SCENARIOS),
        help="Ejecuta solo un escenario.",
    )
    parser.add_argument("--force-features", action="store_true", help="Ignora la caché de características.")
    parser.add_argument("--dry-run", action="store_true", help="Muestra la grilla sin entrenar.")
    args = parser.parse_args()

    planned = experiment_configs(quick=args.quick)
    if args.only:
        wanted = {token.strip().upper() for token in args.only.split(",") if token.strip()}
        unknown = wanted - {cfg.experiment for cfg in planned}
        if unknown:
            raise SystemExit(f"Experimentos desconocidos: {sorted(unknown)}")
        planned = [cfg for cfg in planned if cfg.experiment in wanted]
    if args.scenario:
        planned = [cfg for cfg in planned if cfg.scenario == args.scenario]

    print(f"Configuraciones a ejecutar: {len(planned)}")
    for cfg in planned:
        print(f"  - {cfg.config_id}")
    if args.dry_run:
        return 0

    rows: list[dict] = []
    confusions: dict[str, np.ndarray] = {}
    loaded: dict[tuple[str, str], dict] = {}

    for index, cfg in enumerate(planned, start=1):
        scenario = SCENARIOS[cfg.scenario]
        cache_key = (scenario.name, cfg.representation)
        if cache_key not in loaded:
            print(
                f"\n[{index}/{len(planned)}] Cargando escenario {scenario.name} "
                f"({cfg.representation})...",
                flush=True,
            )
            loaded[cache_key] = load_scenario_data(
                scenario, cfg.representation, force=args.force_features
            )
        data = loaded[cache_key]

        print(f"\n[{index}/{len(planned)}] {cfg.config_id}", flush=True)
        row, cm = run_config(cfg, data)
        rows.append(row)
        confusions[cfg.config_id] = cm

        accuracy = row["accuracy"]
        f1 = row["macro_f1"]
        top3 = row["top3_accuracy"]
        top3_txt = f"{top3:.3f}" if top3 is not None else "  n/a"
        print(
            f"    acc={accuracy:.4f}  macro_f1={f1:.4f}  top3={top3_txt}  "
            f"t={row['total_seconds']:.1f}s  {row['model_kb']} KB",
            flush=True,
        )

        # Guardado incremental para no perder trabajo en ejecuciones largas.
        append_results(rows, confusions)

    results = append_results(rows, {})
    write_summary(results)
    print(f"\nResultados: {EXPERIMENTS_CSV}")
    print(f"Resumen:    {SUMMARY_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
