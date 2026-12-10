import streamlit as st

from pages._shared import get_recognizer, show_prediction, get_model_container
from src.inference import decode_image_bytes


col1, col2 = st.columns(2)

with col1:
    st.title("Subir archivo")
    st.write("Carga una imagen con un único carácter para obtener una predicción.")

model_name = ""
with col2:
    with st.container(horizontal_alignment="right"):
        _, model_name = get_model_container()

with st.bottom:
    uploaded = st.file_uploader(
    "Selecciona una imagen",
    type=["png", "jpg", "jpeg", "bmp", "webp"],
)

recognizer = get_recognizer(model_name)


if uploaded is not None and recognizer is not None:
    image = decode_image_bytes(uploaded.getvalue())
    show_prediction(recognizer, image)
