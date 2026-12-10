"""Funciones compartidas por las páginas de Streamlit."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src import config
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

def _get_default_index():
    available = _get_models()
    return available.index("combined") if "combined" in available else 0

def get_model_container():
    container = st.container(border=True, width=300, horizontal_alignment="right")
    with container:
        st.markdown("### Modelos")
        model_name = st.selectbox(
                    options=_get_models(),
                    index=_get_default_index(),
                    label="Modelos",
                    label_visibility="collapsed",
                    format_func=lambda name: MODEL_LABELS[name],
                    )
    return container, model_name

def select_model():
    available = _get_models()
    if not available:
        st.error(
            "No hay modelos entrenados. Ejecuta "
            "`scripts/train_final_models.py` para generarlos."
        )
        return None

    default_index = available.index("combined") if "combined" in available else 0
    with st.sidebar:
        model_name = st.selectbox(
            "Clasificador",
            available,
            index=default_index,
            format_func=lambda name: MODEL_LABELS[name],
        )
    return get_recognizer(model_name)


def show_prediction(recognizer, image: np.ndarray) -> None:
    processed = recognizer.preprocess(image)
    predictions = recognizer.predict_array(image, top_k=5)

    left, right = st.columns([1, 2], wrap=False)
    with left:
        st.image(image, caption="Entrada", width="content")
        st.image(processed, caption="Preprocesado (64×64)", clamp=True)
    with right:
        best = predictions[0]
        st.subheader(
            f"{best.label} {config.CLASS_INFO[best.label]["pinyin"]}: Confianza: {best.confidence:.1%}"
        )
        table = pd.DataFrame(
            [
                {
                    "Carácter": prediction.label,
                    "Pinyin": config.CLASS_INFO[prediction.label]["pinyin"],
                    "Significado": config.CLASS_INFO[prediction.label]["meaning"],
                    "Confianza": prediction.confidence,
                }
                for prediction in predictions
            ]
        )
        st.dataframe(
            table.style.format({"Confianza": "{:.2%}"}),
            hide_index=True,
            width="stretch",
        )
        st.bar_chart(table.set_index("Carácter")["Confianza"])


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
