"""Funciones compartidas por las páginas de Streamlit."""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src import config
from src.features import extract_features
from src.inference import MODEL_DIRS, load_recognizer

MODEL_LABELS = {
    "combined": "Combinado (impreso + manuscrito)",
    "printed": "Impreso",
    "handwritten": "Manuscrito (CASIA)",
}


@st.cache_resource(show_spinner="Cargando modelo…")
def get_recognizer(name: str):
    return load_recognizer(name)


def _get_models():
    return [
        name
        for name in ("combined", "printed", "handwritten")
        if (MODEL_DIRS[name] / "config.json").exists()
    ]


def _get_default_index(available: list[str]) -> int:
    if not available:
        return 0
    return available.index("combined") if "combined" in available else 0


def get_model_container():
    available = _get_models()
    container = st.container(border=True, width=300)
    with container:
        st.markdown("### Modelos")
        if not available:
            st.warning("No hay modelos. Entrénalos con `scripts/train_final_models.py`.")
            return container, None
        model_name = st.selectbox(
            options=available,
            index=_get_default_index(available),
            label="Modelo de reconocimiento",
            label_visibility="collapsed",
            format_func=lambda name: MODEL_LABELS[name],
        )
    return container, model_name


def _pca_plot_data(recognizer, image: np.ndarray) -> tuple[pd.DataFrame, float] | None:
    model = recognizer.model
    if model.pca is None or model.pca.n_components_ < 2:
        return None

    processed = recognizer.preprocess(image)
    features = extract_features([processed], model.representation)
    input_point = model.transform(features)[0, :2]

    rows = []
    estimator = model.estimator
    support_vectors = getattr(estimator, "support_vectors_", None)
    support_counts = getattr(estimator, "n_support_", None)
    estimator_classes = getattr(estimator, "classes_", None)
    if (
        support_vectors is not None
        and support_counts is not None
        and estimator_classes is not None
        and len(support_vectors) == int(np.sum(support_counts))
    ):
        support_labels = np.repeat(estimator_classes, support_counts)
        rng = np.random.default_rng(config.SEED)
        for class_id in np.unique(support_labels):
            indices = np.flatnonzero(support_labels == class_id)
            if len(indices) > 40:
                indices = rng.choice(indices, size=40, replace=False)
            for index in indices:
                rows.append(
                    {
                        "PC1": float(support_vectors[index, 0]),
                        "PC2": float(support_vectors[index, 1]),
                        "Clase": config.ID_TO_CLASS[int(class_id)],
                    }
                )

    rows.append(
        {"PC1": float(input_point[0]), "PC2": float(input_point[1]), "Clase": "Entrada"}
    )
    explained = float(model.pca.explained_variance_ratio_[:2].sum())
    return pd.DataFrame(rows), explained


def show_prediction(recognizer, image: np.ndarray) -> None:
    processed, stages = recognizer.preprocess_with_stages(image)
    predictions = recognizer.predict_array(image, top_k=5)

    with st.expander("Ver etapas del preprocesamiento"):
        stage_labels = {
            "gray": "Escala de grises",
            "binary": "Umbral Otsu + polaridad",
            "cleaned": "Limpieza morfológica",
            "cropped": "Recorte y padding",
            "resized": "Redimensionado",
            "centered": "Resultado centrado (64×64)",
        }
        stage_columns = st.columns(3)
        for index, (key, label) in enumerate(stage_labels.items()):
            with stage_columns[index % len(stage_columns)]:
                st.image(stages[key], caption=label, clamp=True, width="stretch")

    left, right = st.columns([1, 2], wrap=False)
    with left:
        st.image(image, caption="Entrada", width="content")
        st.image(processed, caption="Preprocesado (64×64)", clamp=True, width="stretch")
    with right:
        best = predictions[0]
        class_info = config.CLASS_INFO[best.label]
        st.subheader(f"{best.label} · {class_info['pinyin']}")
        st.metric("Puntuación relativa", f"{best.confidence:.1%}")
        cutoff = recognizer.model.meta.get("validation_confidence_cutoff")
        if cutoff is not None and best.confidence < float(cutoff):
            st.warning(
                "Puntuación baja respecto del umbral de validación. Esto no "
                "confirma que el carácter sea desconocido o esté fuera del vocabulario."
            )
        elif cutoff is not None:
            st.caption(
                "La puntuación supera el umbral heurístico derivado de validación; "
                "no es una probabilidad calibrada."
            )

        model_name = recognizer.name
        model_directory = MODEL_DIRS.get(model_name)
        metrics_path = model_directory / "metrics.json" if model_directory else None
        if metrics_path is not None and metrics_path.exists():
            with metrics_path.open(encoding="utf-8") as file:
                metrics = json.load(file)
            class_metrics = next(
                (
                    row
                    for row in metrics.get("per_class", {}).get("val", [])
                    if row.get("label") == best.label
                ),
                None,
            )
            if class_metrics is not None:
                st.metric(
                    "Accuracy de validación de esta clase",
                    f"{class_metrics['accuracy']:.1%}",
                )

        table = pd.DataFrame(
            [
                {
                    "Carácter": prediction.label,
                    "Pinyin": config.CLASS_INFO[prediction.label]["pinyin"],
                    "Significado": config.CLASS_INFO[prediction.label]["meaning"],
                    "Traducción": config.CLASS_INFO[prediction.label]["translation"],
                    "Puntuación relativa": prediction.confidence,
                }
                for prediction in predictions
            ]
        )
        st.dataframe(
            table.style.format({"Puntuación relativa": "{:.2%}"}),
            hide_index=True,
            width="stretch",
        )
        st.bar_chart(table.set_index("Carácter")["Puntuación relativa"])

    projection = _pca_plot_data(recognizer, image)
    if projection is None:
        st.info("Este modelo no contiene al menos dos componentes PCA para proyectar.")
    else:
        points, explained = projection
        st.subheader("Proyección en el espacio PCA")
        reference_caption = (
            "Los puntos de referencia son vectores de soporte del SVM."
            if len(points) > 1
            else "Solo se muestra la entrada porque el modelo no expone vectores de soporte."
        )
        st.caption(
            f"Se muestran PC1 y PC2 ({explained:.1%} de la varianza explicada "
            f"por el PCA). {reference_caption}"
        )
        st.scatter_chart(
            points,
            x="PC1",
            y="PC2",
            color="Clase",
            height=420,
            width="stretch",
        )


@st.cache_data(show_spinner=False)
def example_samples(source: str, n: int, seed: int) -> list[dict]:
    directory = {
        "printed": config.PRINTED_SPLITS_DIR,
        "handwritten": config.CASIA_SPLITS_DIR,
    }[source]
    split_path = directory / "test.csv"
    if not split_path.exists():
        return []

    frame = pd.read_csv(split_path, dtype={"label": str})
    sample = frame.sample(n=min(n, len(frame)), random_state=seed)
    return [
        {"path": Path(config.PROJECT_ROOT / row.path), "label": row.label}
        for row in sample.itertuples()
        if Path(config.PROJECT_ROOT / row.path).exists()
    ]


def read_image(path: Path) -> np.ndarray | None:
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
