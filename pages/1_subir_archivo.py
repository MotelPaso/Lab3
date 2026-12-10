import streamlit as st

from pages._shared import get_recognizer, show_prediction, get_model_container
from src.inference import decode_image_bytes


col1, col2 = st.columns(2)

with col1:
    st.title("Subir archivo")
    st.write(
        "Esta página permite probar el reconocedor con una imagen propia. Para "
        "que la salida sea interpretable, utiliza una imagen con un solo "
        "carácter chino claramente visible; el modelo no separa caracteres "
        "cuando recibe una palabra o una línea de texto."
    )
    st.caption(
        "Se aceptan PNG, JPG, JPEG, BMP y WebP. Selecciona también el modelo "
        "que quieras evaluar."
    )

model_name = ""
with col2:
    with st.container(horizontal_alignment="right"):
        _, model_name = get_model_container()

if model_name is None:
    st.stop()

with st.bottom:
    uploaded = st.file_uploader(
        "Selecciona una imagen",
        type=["png", "jpg", "jpeg", "bmp", "webp"],
    )

recognizer = get_recognizer(model_name)


if uploaded is not None and recognizer is not None:
    try:
        image = decode_image_bytes(uploaded.getvalue())
    except ValueError as error:
        st.error(str(error))
    else:
        st.write(
            "La imagen se procesa con el mismo flujo usado durante el "
            "entrenamiento: se normaliza, se aísla el carácter y se transforma "
            "a la representación que espera el modelo seleccionado."
        )
        show_prediction(recognizer, image)
else:
    st.info(
        "Cuando cargues una imagen, podrás revisar las etapas del "
        "preprocesamiento junto con la predicción y sus cinco alternativas."
    )
