"""Aplicación Streamlit multipágina para reconocer caracteres chinos."""

import streamlit as st

st.set_page_config(
    page_title="Reconocedor de caracteres chinos",
    page_icon="汉",
    layout="wide",
)

pages = [
    st.Page(
        "pages/0_introduccion.py",
        title="Introducción",
        icon=":material/home:",
        default=True,
    ),
    st.Page("pages/1_subir_archivo.py", title="Subir archivo", icon=":material/upload_file:"),
    st.Page(
        "pages/2_ejemplos_dataset.py",
        title="Ejemplos del dataset",
        icon=":material/image_search:",
    ),
    st.Page("pages/3_metodologia.py", title="Metodología", icon=":material/route:"),
    st.Page("pages/4_diagrama_uml.py", title="Diagrama UML", icon=":material/account_tree:"),
    st.Page("pages/5_resultados.py", title="Resultados", icon=":material/analytics:"),
    st.Page("pages/6_conclusiones.py", title="Conclusiones", icon=":material/flag:"),
]

page = st.navigation(pages, position="top", expanded=True)
page.run()
