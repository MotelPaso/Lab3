#!/usr/bin/env python3
"""Crea los splits de impreso, manuscrito (CASIA) y combinado.

- **Impreso**: 70/15/15 agrupado por ``group_id`` (GroupShuffleSplit).
- **CASIA**: train/test oficiales del espejo de HF; validación = 15 % de los
  escritores de train (agrupado por ``group_id``). Nunca se comparte escritor.
- **Combinado**: unión de impreso + CASIA por split, con columna ``source``.

Uso:
    .venv/bin/python scripts/make_splits.py            # los tres
    .venv/bin/python scripts/make_splits.py --only casia
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import config  # noqa: E402

SPLIT_NAMES = ("train", "val", "test")


def _subset(df: pd.DataFrame, indices) -> pd.DataFrame:
    return df.iloc[indices].reset_index(drop=True)


def _check_no_leak(splits: dict[str, pd.DataFrame]) -> None:
    groups = {name: set(part["group_id"]) for name, part in splits.items()}
    overlaps = {
        "train∩val": groups["train"] & groups["val"],
        "train∩test": groups["train"] & groups["test"],
        "val∩test": groups["val"] & groups["test"],
    }
    if any(overlaps.values()):
        raise RuntimeError(f"Fuga de group_id entre splits: {overlaps}")


def _validate_labels(df: pd.DataFrame, origin: str) -> None:
    unknown = set(df["label"]) - set(config.CLASSES)
    if unknown:
        raise RuntimeError(f"[{origin}] Etiquetas fuera del vocabulario: {sorted(unknown)}")


def make_printed() -> dict[str, pd.DataFrame]:
    """70/15/15 agrupado por ``group_id`` sobre el dataset impreso."""
    if not config.PRINTED_METADATA_PATH.exists():
        raise FileNotFoundError(
            f"No existe {config.PRINTED_METADATA_PATH}. "
            "Ejecuta primero scripts/generate_printed_dataset.py"
        )
    df = pd.read_csv(config.PRINTED_METADATA_PATH, dtype={"label": str})
    if df.empty:
        raise RuntimeError("El metadata impreso está vacío")
    _validate_labels(df, "printed")

    train_idx, rest_idx = next(
        GroupShuffleSplit(
            n_splits=1, train_size=0.70, random_state=config.SEED
        ).split(df, groups=df["group_id"])
    )
    rest = _subset(df, rest_idx)
    val_idx, test_idx = next(
        GroupShuffleSplit(
            n_splits=1, train_size=0.50, random_state=config.SEED
        ).split(rest, groups=rest["group_id"])
    )

    splits = {
        "train": _subset(df, train_idx),
        "val": _subset(rest, val_idx),
        "test": _subset(rest, test_idx),
    }
    for part in splits.values():
        part["source"] = "printed"
    _check_no_leak(splits)
    return splits


def make_casia() -> dict[str, pd.DataFrame]:
    """Train/test oficiales + validación del 15 % de escritores de train."""
    if not config.CASIA_METADATA_PATH.exists():
        raise FileNotFoundError(
            f"No existe {config.CASIA_METADATA_PATH}. "
            "Ejecuta primero scripts/import_casia.py"
        )
    df = pd.read_csv(config.CASIA_METADATA_PATH, dtype={"label": str})
    if df.empty:
        raise RuntimeError("El metadata CASIA está vacío")
    _validate_labels(df, "casia")

    official_train = df[df["official_split"] == "train"].reset_index(drop=True)
    official_test = df[df["official_split"] == "test"].reset_index(drop=True)
    if official_train.empty or official_test.empty:
        raise RuntimeError(
            "CASIA necesita muestras en los splits oficiales train y test"
        )

    fit_idx, val_idx = next(
        GroupShuffleSplit(
            n_splits=1, train_size=0.85, random_state=config.SEED
        ).split(official_train, groups=official_train["group_id"])
    )

    splits = {
        "train": _subset(official_train, fit_idx),
        "val": _subset(official_train, val_idx),
        "test": official_test,
    }
    for part in splits.values():
        part["source"] = "handwritten"
    _check_no_leak(splits)
    return splits


def make_combined(
    printed: dict[str, pd.DataFrame], casia: dict[str, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    """Une impreso + CASIA por split conservando la procedencia."""
    splits = {}
    for name in SPLIT_NAMES:
        part = pd.concat(
            [printed[name], casia[name]], ignore_index=True, sort=False
        )
        part["label"] = part["label"].astype(str)
        splits[name] = part
    _check_no_leak(splits)
    return splits


def write_splits(splits: dict[str, pd.DataFrame], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in SPLIT_NAMES:
        part = splits[name]
        part[config.SPLIT_COLUMNS].to_csv(
            directory / f"{name}.csv", index=False, encoding="utf-8"
        )


def report(title: str, splits: dict[str, pd.DataFrame], directory: Path) -> None:
    total = sum(len(part) for part in splits.values())
    print(f"\n### {title} — {total} imágenes")
    for name in SPLIT_NAMES:
        part = splits[name]
        counts = part["label"].value_counts().reindex(config.CLASSES, fill_value=0)
        sources = part["source"].value_counts().to_dict() if "source" in part else {}
        print(
            f"{name:5s}: {len(part):5d} | grupos={part['group_id'].nunique():4d} | "
            f"por clase min={counts.min()} max={counts.max()} | "
            f"clases={int((counts > 0).sum())} | fuentes={sources}"
        )
        print(f"       -> {directory / (name + '.csv')}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        choices=["printed", "casia", "combined"],
        default=None,
        help="Genera solo un tipo de split (por defecto: los tres).",
    )
    args = parser.parse_args()

    printed: dict[str, pd.DataFrame] | None = None
    casia: dict[str, pd.DataFrame] | None = None

    if args.only in (None, "printed", "combined"):
        printed = make_printed()
        write_splits(printed, config.PRINTED_SPLITS_DIR)
        report("Impreso", printed, config.PRINTED_SPLITS_DIR)

    if args.only in (None, "casia", "combined"):
        casia = make_casia()
        write_splits(casia, config.CASIA_SPLITS_DIR)
        report("CASIA (manuscrito)", casia, config.CASIA_SPLITS_DIR)

    if args.only in (None, "combined"):
        if printed is None:
            printed = make_printed()
        if casia is None:
            casia = make_casia()
        combined = make_combined(printed, casia)
        write_splits(combined, config.COMBINED_SPLITS_DIR)
        report("Combinado", combined, config.COMBINED_SPLITS_DIR)

    print("\nSplits escritos correctamente.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
