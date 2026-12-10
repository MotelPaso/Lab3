import streamlit as st

st.title("汉 — Reconocedor de caracteres chinos")
st.subheader("Un recorrido por el reconocimiento de caracteres")
st.markdown(
    """
Este proyecto estudia cómo construir un reconocedor de caracteres chinos
utilizando técnicas clásicas de visión por computador. En vez de tratar la
imagen como texto completo, el sistema recibe la imagen de **un solo carácter**
y decide a cuál de las 20 clases conocidas pertenece. El vocabulario incluye
los números del uno al diez y otros caracteres frecuentes, como persona,
estudiante, país y agua.

La aplicación reúne dos propósitos. Por una parte, permite probar los modelos
con imágenes cargadas por el usuario o con ejemplos impresos y manuscritos del
conjunto de datos. Por otra, presenta las decisiones que forman el proyecto:
cómo se prepararon los datos, qué representaciones y clasificadores se
compararon, qué resultados se obtuvieron y cuáles son las limitaciones de la
solución.
"""
)

st.subheader("Cómo explorar la aplicación")
st.markdown(
    """
Comienza en **Subir archivo** si tienes una imagen propia; procura que contenga
un único carácter y que este se distinga del fondo. La página muestra la
preparación de la imagen, la clase mejor puntuada y las alternativas más
probables según el modelo seleccionado.

En **Ejemplos del dataset** puedes cambiar entre imágenes impresas y
manuscritas. Cada ejemplo incluye su etiqueta real, lo que permite comparar la
predicción con la clase de referencia. Las secciones **Metodología**,
**Diagrama UML**, **Resultados** y **Conclusiones** explican cómo se construyó
el sistema y cómo interpretar su desempeño.
"""
)

st.info(
    "El reconocedor solo distingue las 20 clases incluidas en su vocabulario. "
    "No segmenta palabras ni traduce texto chino."
)
