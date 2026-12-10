#!/usr/bin/env python3
"""Resume los resultados del Paso 3 en un informe Markdown.

Lee ``artifacts/experiments.csv``, ``artifacts/models/*/metrics.json`` y
``data/casia/summary.json`` y escribe ``reports/RESULTS.md``.

Uso:
    .venv/bin/python scripts/summarize_results.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import config  # noqa: E402

OUTPUT = config.REPORTS_DIR / "RESULTS.md"


def _md_table(frame: pd.DataFrame) -> str:
    headers = list(frame.columns)
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def dataset_section() -> list[str]:
    lines = ["## Datos", ""]
    printed_meta = config.PRINTED_METADATA_PATH
    if printed_meta.exists():
        frame = pd.read_csv(printed_meta, dtype={"label": str})
        lines.append(
            f"- Impreso: **{len(frame)}** imágenes, "
            f"{frame['label'].nunique()} clases, "
            f"{frame['group_id'].nunique()} grupos."
        )
    if config.CASIA_SUMMARY_PATH.exists():
        with open(config.CASIA_SUMMARY_PATH, encoding="utf-8") as handle:
            summary = json.load(handle)["splits"]
        for split, values in summary.items():
            lines.append(
                f"- CASIA {split}: **{values['images']}** imágenes, "
                f"{values['writers']} escritores, "
                f"{values['per_class_min']}–{values['per_class_max']} por clase."
            )
    lines.append("")
    return lines


def experiments_section() -> list[str]:
    path = config.ARTIFACTS_DIR / "experiments.csv"
    if not path.exists():
        return ["## Experimentos", "", "_Sin resultados todavía._", ""]
    frame = pd.read_csv(path)
    frame = frame.sort_values(["experiment", "accuracy"], ascending=[True, False])
    table = frame[
        [
            "experiment",
            "scenario",
            "representation",
            "pca_k",
            "classifier",
            "weights",
            "accuracy",
            "macro_f1",
            "top3_accuracy",
            "total_seconds",
            "model_kb",
        ]
    ].copy()
    for column in ("accuracy", "macro_f1", "top3_accuracy"):
        table[column] = table[column].map(
            lambda value: "—" if pd.isna(value) else f"{value:.4f}"
        )
    table["pca_k"] = table["pca_k"].map(lambda value: "—" if pd.isna(value) else int(value))
    table["total_seconds"] = table["total_seconds"].map(lambda value: f"{value:.1f}")
    table["model_kb"] = table["model_kb"].map(lambda value: f"{value:.0f}")
    lines = ["## Experimentos (ordenados por accuracy dentro de cada bloque)", ""]
    lines.append(_md_table(table.rename(columns={"pca_k": "PCA k", "model_kb": "modelo KB"})))
    lines.append("")

    lines.append("### Mejor configuración por escenario")
    lines.append("")
    rows = []
    for scenario, part in frame.groupby("scenario"):
        best = part.sort_values("accuracy", ascending=False).iloc[0]
        rows.append(
            {
                "escenario": scenario,
                "configuración": best["config_id"],
                "accuracy": f"{best['accuracy']:.4f}",
                "macro-F1": f"{best['macro_f1']:.4f}",
                "modelo KB": f"{best['model_kb']:.0f}",
            }
        )
    lines.append(_md_table(pd.DataFrame(rows)))
    lines.append("")
    return lines


def models_section() -> list[str]:
    lines = ["## Modelos finales", ""]
    rows = []
    for name in ("printed", "handwritten", "combined"):
        path = config.ARTIFACTS_DIR / "models" / name / "metrics.json"
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as handle:
            metrics = json.load(handle)
        rows.append(
            {
                "modelo": name,
                "val acc": f"{metrics['accuracy'].get('val', float('nan')):.4f}",
                "val F1": f"{metrics['macro_f1'].get('val', float('nan')):.4f}",
                "test acc": f"{metrics['accuracy'].get('test', float('nan')):.4f}",
                "test F1": f"{metrics['macro_f1'].get('test', float('nan')):.4f}",
                "KB": f"{metrics.get('model_kb', 0):.0f}",
            }
        )
    if not rows:
        lines.append("_Sin modelos entrenados todavía._")
    else:
        lines.append(_md_table(pd.DataFrame(rows)))
    lines.append("")
    return lines


def figures_section() -> list[str]:
    lines = ["## Figuras", ""]
    expected = [
        "pca_explained_variance.png",
        "pca_k_sweep.png",
        "classifier_comparison.png",
        "domain_comparison.png",
        "confusion_printed.png",
        "confusion_handwritten.png",
        "confusion_combined.png",
        "errors_handwritten.png",
        "errors_combined.png",
    ]
    for name in expected:
        if (config.REPORTS_DIR / name).exists():
            lines.append(f"- `{name}`")
    lines.append("")
    return lines


def main() -> int:
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Resultados — Paso 3",
        "",
        "Reconocimiento de 20 caracteres chinos con HOG/PCA y clasificadores clásicos.",
        "",
    ]
    lines += dataset_section()
    lines += experiments_section()
    lines += models_section()
    lines += figures_section()
    lines += [
        "## Nota metodológica",
        "",
        "Los splits se agrupan por `group_id` (render impreso o escritor CASIA) para",
        "evitar fuga de información. El escenario `combined` pondera ambas fuentes al",
        "50 % sin descartar muestras. Las confidencias del SVM se obtienen con softmax",
        "sobre `decision_function`, por lo que son una proxy del margen, no",
        "probabilidades calibradas.",
        "",
        "Datos manuscritos: CASIA-HWDB (Liu et al., ICDAR 2011), uso académico.",
        "",
    ]
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Informe escrito en {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
