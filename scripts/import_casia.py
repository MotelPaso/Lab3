#!/usr/bin/env python3
"""Importa un subconjunto de CASIA-HWDB (carácter aislado) desde Hugging Face.

Origen: ``UndefinedCpp/casia-char-1`` (espejo académico de CASIA-HWDB).

Estrategia (robusta frente a límites de tasa de HF):
1. Ordenar los shards por versión (1.0, 1.1, 1.2) y número de chunk.
2. Descargar **un shard a la vez** con ``huggingface_hub``, filtrarlo localmente
   y borrarlo. Así se hace una sola petición HTTP por archivo en vez de miles
   de lecturas remotas por rangos.
3. Guardar en ``data/casia/_cache/<split>/<shard>.pkl`` lo extraído de cada
   shard (posiciones de símbolos + filas de las 20 clases). Si el proceso se
   interrumpe, al relanzarlo se reutiliza la caché y se continúa.
4. Detectar los escritores con las filas de símbolos (etiquetas de longitud 2):
   cada escritor empieza con su bloque de símbolos y los shards son contiguos.
5. Ensamblar metadatos y guardar los PNG en ``data/casia/images/<clase>/``.

Uso:
    .venv/bin/python scripts/import_casia.py --splits test
    .venv/bin/python scripts/import_casia.py
    .venv/bin/python scripts/import_casia.py --force --keep-files
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import config  # noqa: E402

REPO = "UndefinedCpp/casia-char-1"
VERSIONS = ("1.0", "1.1", "1.2")
CACHE_ROOT = config.CASIA_DIR / "_cache"
DOWNLOAD_DIR = CACHE_ROOT / "_downloads"


# ---------------------------------------------------------------------------
# Listado y descarga
# ---------------------------------------------------------------------------
def list_split_files(split: str) -> list[tuple[str, str]]:
    """Devuelve ``(versión, nombre_archivo)`` en el orden del dataset."""
    from huggingface_hub import HfApi

    repo_files = [
        f
        for f in HfApi().list_repo_files(REPO, repo_type="dataset")
        if f.endswith(".parquet")
    ]
    ordered: list[tuple[str, str]] = []
    for version in VERSIONS:
        pattern = re.compile(
            rf"handwrite-{re.escape(version)}-{split}_chunk(\d+)\.parquet$"
        )
        chunks = sorted(
            (int(m.group(1)), f) for f in repo_files if (m := pattern.match(f))
        )
        ordered.extend((version, f) for _, f in chunks)
    if not ordered:
        raise RuntimeError(f"No se encontraron shards para el split {split!r}")
    return ordered


def download_shard(name: str, attempts: int = 5) -> Path:
    """Descarga un shard con reintentos y respeto de ``Retry-After``."""
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return Path(
                hf_hub_download(
                    repo_id=REPO,
                    filename=name,
                    repo_type="dataset",
                    local_dir=str(DOWNLOAD_DIR),
                )
            )
        except HfHubHTTPError as error:  # 429, 5xx, etc.
            last_error = error
            retry_after = 0
            response = getattr(error, "response", None)
            if response is not None:
                try:
                    retry_after = int(response.headers.get("Retry-After", 0))
                except (TypeError, ValueError):
                    retry_after = 0
            wait = max(retry_after, 5 * attempt)
            print(
                f"    [reintento {attempt}/{attempts}] {error}; esperando {wait}s",
                flush=True,
            )
            time.sleep(wait)
    raise RuntimeError(f"No se pudo descargar {name}: {last_error}")


# ---------------------------------------------------------------------------
# Extracción por shard
# ---------------------------------------------------------------------------
def extract_shard(path: Path, classes: set[str]) -> dict:
    """Lee un shard y devuelve símbolos y filas de las clases pedidas."""
    table = pq.read_table(path, columns=["label", "image"])
    labels = table.column("label").to_pylist()
    images = table.column("image").to_pylist()
    n_rows = len(labels)

    symbol_rows: list[int] = []
    selected: list[tuple[int, str, bytes]] = []
    for index, (label, image) in enumerate(zip(labels, images)):
        if label is None:
            continue
        if len(label) == 2:
            symbol_rows.append(index)
        elif label in classes:
            selected.append((index, label, image))
    return {"n_rows": n_rows, "symbols": symbol_rows, "selected": selected}


def process_split(
    split: str,
    *,
    limit_files: int | None,
    keep_files: bool,
    refresh: bool,
) -> dict:
    started = time.time()
    shards = list_split_files(split)
    if limit_files:
        shards = shards[:limit_files]
    cache_dir = CACHE_ROOT / split
    cache_dir.mkdir(parents=True, exist_ok=True)

    classes = set(config.CLASSES)
    total_rows = 0
    for index, (version, name) in enumerate(shards, start=1):
        cache_file = cache_dir / f"{name.removesuffix('.parquet')}.pkl"
        if cache_file.exists() and not refresh:
            with open(cache_file, "rb") as handle:
                payload = pickle.load(handle)
            total_rows += payload["n_rows"]
            print(
                f"[{split}] {index:3d}/{len(shards)} cache {name} "
                f"({len(payload['selected'])} muestras)",
                flush=True,
            )
            continue

        local = download_shard(name)
        payload = extract_shard(local, classes)
        payload["version"] = version
        with open(cache_file, "wb") as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        total_rows += payload["n_rows"]
        print(
            f"[{split}] {index:3d}/{len(shards)} {name} "
            f"({payload['n_rows']} filas, {len(payload['selected'])} muestras)",
            flush=True,
        )
        if not keep_files:
            local.unlink(missing_ok=True)
            # También el enlace/duplicado en la caché de HF si existe.
            for candidate in (
                DOWNLOAD_DIR / ".cache" / "huggingface" / "download" / name,
            ):
                if candidate.exists():
                    candidate.unlink()

    elapsed = time.time() - started
    print(
        f"[{split}] shards procesados en {elapsed:.1f}s ({total_rows} filas)",
        flush=True,
    )
    return {
        "split": split,
        "shards": [name for _, name in shards],
        "versions": [version for version, _ in shards],
        "cache_dir": cache_dir,
    }


# ---------------------------------------------------------------------------
# Ensamblado
# ---------------------------------------------------------------------------
def assemble_split(meta: dict) -> list[dict]:
    """Reconstruye escritores y guarda los PNG del split."""
    split = meta["split"]
    cache_dir = meta["cache_dir"]

    global_symbols: list[int] = []
    rows: list[dict] = []
    offset = 0
    for name, version in zip(meta["shards"], meta["versions"]):
        cache_file = cache_dir / f"{name.removesuffix('.parquet')}.pkl"
        with open(cache_file, "rb") as handle:
            payload = pickle.load(handle)
        global_symbols.extend(offset + position for position in payload["symbols"])
        for row_index, label, image in payload["selected"]:
            rows.append(
                {
                    "g": offset + row_index,
                    "label": label,
                    "image": image,
                    "version": version,
                }
            )
        offset += payload["n_rows"]

    if not rows:
        raise RuntimeError(f"[{split}] No se extrajo ninguna muestra")
    if not global_symbols:
        raise RuntimeError(f"[{split}] No se encontraron filas de símbolos")

    positions = np.sort(np.asarray(global_symbols, dtype=np.int64))
    starts = positions[np.concatenate(([True], np.diff(positions) > 1))]
    print(f"[{split}] {len(starts)} escritores detectados", flush=True)

    frame = pd.DataFrame(rows)
    frame["writer_id"] = np.searchsorted(
        starts, frame["g"].to_numpy(), side="right"
    ) - 1
    frame["class_id"] = frame["label"].map(config.CLASS_TO_ID)
    frame = frame.sort_values(["writer_id", "class_id", "g"]).reset_index(drop=True)

    config.CASIA_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    counters: dict[tuple[int, str], int] = {}
    for row in frame.itertuples():
        buffer = np.frombuffer(row.image, dtype=np.uint8)
        image = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
        if image is None:
            raise RuntimeError(f"PNG inválido en {split}, fila global {row.g}")
        height, width = image.shape[:2]

        key = (int(row.writer_id), row.label)
        index = counters.get(key, 0)
        counters[key] = index + 1

        out_path = (
            config.CASIA_IMAGES_DIR
            / row.label
            / f"{split}_{int(row.writer_id):04d}_{index:02d}.png"
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(row.image)

        records.append(
            {
                "path": out_path.relative_to(config.PROJECT_ROOT).as_posix(),
                "label": row.label,
                "class_id": int(row.class_id),
                "source": "handwritten",
                "official_split": split,
                "writer_id": int(row.writer_id),
                "group_id": f"casia-{split}-{int(row.writer_id):04d}",
                "version": row.version,
                "width": int(width),
                "height": int(height),
            }
        )
    print(f"[{split}] {len(records)} imágenes guardadas", flush=True)
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--splits",
        default="train,test",
        help="Splits a importar, separados por coma (train,test).",
    )
    parser.add_argument(
        "--force", action="store_true", help="Reescribe los PNG ya existentes."
    )
    parser.add_argument(
        "--limit-files",
        type=int,
        default=None,
        help="Limita el número de shards por split (útil para pruebas).",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Ignora la caché de shards y vuelve a descargar.",
    )
    parser.add_argument(
        "--keep-files",
        action="store_true",
        help="Conserva los parquet descargados (por defecto se borran).",
    )
    parser.add_argument(
        "--assemble-only",
        action="store_true",
        help="Solo ensambla a partir de la caché de shards existente.",
    )
    args = parser.parse_args()

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    unknown = set(splits) - {"train", "test"}
    if unknown:
        raise SystemExit(f"Splits no válidos: {sorted(unknown)}")

    metas: list[dict] = []
    for split in splits:
        if args.assemble_only:
            shards = list_split_files(split)
            if args.limit_files:
                shards = shards[:args.limit_files]
            cache_dir = CACHE_ROOT / split
            if not cache_dir.exists():
                raise SystemExit(f"No hay caché para {split} en {cache_dir}")
            metas.append(
                {
                    "split": split,
                    "shards": [name for _, name in shards],
                    "versions": [version for version, _ in shards],
                    "cache_dir": cache_dir,
                }
            )
        else:
            metas.append(
                process_split(
                    split,
                    limit_files=args.limit_files,
                    keep_files=args.keep_files,
                    refresh=args.refresh,
                )
            )

    all_records: list[dict] = []
    for meta in metas:
        all_records.extend(assemble_split(meta))

    config.CASIA_DIR.mkdir(parents=True, exist_ok=True)
    metadata = pd.DataFrame.from_records(all_records)
    columns = [
        "path",
        "label",
        "class_id",
        "source",
        "official_split",
        "writer_id",
        "group_id",
        "version",
        "width",
        "height",
    ]
    metadata = metadata[columns]
    metadata.to_csv(config.CASIA_METADATA_PATH, index=False, encoding="utf-8")

    summary: dict = {"splits": {}}
    for split in splits:
        part = metadata[metadata["official_split"] == split]
        counts = part.groupby("label", sort=False).size().reindex(
            config.CLASSES, fill_value=0
        )
        summary["splits"][split] = {
            "images": int(len(part)),
            "writers": int(part["group_id"].nunique()),
            "per_class_min": int(counts.min()),
            "per_class_max": int(counts.max()),
            "per_class": {k: int(v) for k, v in counts.items()},
        }
        print(
            f"[{split}] imágenes={len(part)} escritores={part['group_id'].nunique()} "
            f"min/clase={counts.min()} max/clase={counts.max()}"
        )

    with open(config.CASIA_SUMMARY_PATH, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(f"Metadatos: {config.CASIA_METADATA_PATH}")
    print(f"Resumen:   {config.CASIA_SUMMARY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
