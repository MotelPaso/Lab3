import random
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from pages._shared import (
    MODEL_LABELS,
    example_samples,
    get_model_container,
    get_recognizer,
    read_image,
    show_prediction,
)
from src import config


def padded_example_image(path: Path, size: int = 100, padding: int = 16):
    image = read_image(path)
    if image is None:
        return None

    height, width = image.shape[:2]
    available = size - 2 * padding
    scale = min(available / width, available / height)
    resized = cv2.resize(
        image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
    )

    corners = np.stack(
        (image[0, 0], image[0, -1], image[-1, 0], image[-1, -1])
    )
    background = np.median(corners, axis=0).astype(image.dtype)
    canvas_shape = (size, size, *image.shape[2:])
    canvas = np.empty(canvas_shape, dtype=image.dtype)
    canvas[...] = background

    top = (size - resized.shape[0]) // 2
    left = (size - resized.shape[1]) // 2
    canvas[top : top + resized.shape[0], left : left + resized.shape[1]] = resized
    return canvas


col1, col2 = st.columns(2)

with col1:
    st.title("Prueba con ejemplos del dataset")
    st.write(
        "Esta página permite observar cómo responde el modelo ante imágenes que "
        "pertenecen a los conjuntos de prueba del proyecto. Elige si quieres "
        "explorar caracteres impresos, generados con fuentes tipográficas, o "
        "manuscritos, escritos por personas."
    )
    st.caption(
        "Cada tarjeta muestra la etiqueta real, su pinyin y su significado. "
        "Pulsa «Probar» para comparar esa referencia con la predicción."
    )

with col2:
    with st.container(horizontal= True):
        with st.container(horizontal_alignment="right"):
            _, model_name = get_model_container()
        with st.container():
            source = st.radio(
                            "Tipo de ejemplos",
                            ["handwritten", "printed"],
                            format_func=lambda name: MODEL_LABELS[name],
                        )
            if st.button("Cargar otros ejemplos", width="stretch"):
                st.session_state["examples_seed"] = random.randint(0, 1_000_000)

if model_name is None:
    st.stop()

recognizer = get_recognizer(model_name)
data, prediction = st.columns(2, divider=True)

seed = st.session_state.get("examples_seed", 42)
samples = example_samples(source, 8, seed)

with data:
    st.subheader("Ejemplos")
    if not samples:
        st.warning(
            "No se encontraron ejemplos para este origen. Comprueba que se "
            "hayan importado los datos y generado los splits siguiendo las "
            "instrucciones del README."
        )
    else:
        columns = st.columns(4)
        for index, sample in enumerate(samples):
            key = f"example_{source}_{index}_{seed}"
            with columns[index % len(columns)]:
                label_info = config.CLASS_INFO[sample["label"]]
                with st.container(border=True):
                    padded_image = padded_example_image(sample["path"])
                    if padded_image is not None:
                        st.image(padded_image, width="stretch")
                    else:
                        st.warning("No se pudo leer este ejemplo.")
                    st.markdown(
                        f"**{sample['label']} · {label_info['pinyin']}**  \n"
                        f"{label_info['meaning']}"
                    )
                    if st.button("Probar", key=key, width="stretch"):
                        st.session_state["selected_example_path"] = str(sample["path"])

with prediction:
    st.subheader("Predicción")
    selected = st.session_state.get("selected_example_path")
    if selected and recognizer is not None:
        image = read_image(Path(selected))
        if image is not None:
            show_prediction(recognizer, image)
        else:
            st.error("No se pudo leer la imagen seleccionada.")
    else:
        st.info(
            "Selecciona una tarjeta de la columna izquierda. La imagen se "
            "procesará con el modelo elegido y el resultado aparecerá aquí, "
            "junto con las etapas del preprocesamiento y el ranking de clases."
        )
