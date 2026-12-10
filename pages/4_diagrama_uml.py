import streamlit as st

st.title("Diagrama UML")
st.write(
    "Esta página describe cómo se organiza el software y por dónde viaja una "
    "imagen desde que el usuario la selecciona hasta que se obtiene una "
    "predicción. La estructura está escrita en texto para que sirva como guía "
    "al momento de dibujar el diagrama UML definitivo."
)

st.subheader("Componentes y flujo")
st.write(
    "La aplicación tiene dos caminos de entrada equivalentes: el usuario puede "
    "subir una imagen o seleccionar una muestra ya preparada. Ambas páginas "
    "reutilizan los componentes compartidos de `_shared.py`, que cargan el "
    "modelo elegido y presentan su salida. El procesamiento propiamente tal se "
    "mantiene en `src`, separado de la interfaz para que la misma lógica pueda "
    "utilizarse tanto desde Streamlit como desde los scripts."
)
st.code(
    """
Usuario
  | carga imagen / selecciona ejemplo
  v
Streamlit app.py -- st.navigation
  |-- pages/1_subir_archivo.py
  |-- pages/2_ejemplos_dataset.py
  |-- pages/3_metodologia.py
  |-- pages/4_diagrama_uml.py
  |-- pages/5_resultados.py
  `-- pages/6_conclusiones.py
          |
          v
     pages/_shared.py -- selección de modelo y componentes de inferencia
          |
          v
     src/inference.py -- CharacterRecognizer
          |                 | preprocess()
          |                 v
          |             src/preprocess.py
          |                 |
          |                 v
          |             src/features.py
          v
     src/train.py -- TrainedModel
          |-- StandardScaler
          |-- PCA (opcional)
          `-- clasificador sklearn

Preparación offline:
scripts/ -> src/dataset.py -> data/ y artifacts/
""".strip(),
    language="text",
)

st.subheader("Responsabilidad de cada módulo")
st.write(
    "En el flujo de inferencia, `CharacterRecognizer` coordina el "
    "preprocesamiento de la imagen, la extracción de características y la "
    "predicción. `TrainedModel` representa la parte serializable del modelo: "
    "el escalador, el PCA cuando se utiliza y el clasificador. En paralelo, los "
    "scripts preparan datos y splits, construyen matrices de características y "
    "guardan modelos y métricas en disco. La aplicación carga esos artefactos; "
    "no vuelve a entrenar al iniciarse."
)
st.markdown(
    """
| Elemento | Responsabilidad |
| --- | --- |
| `config` | Clases, vocabulario, rutas y parámetros comunes |
| `preprocess_image` | Normaliza la imagen y extrae el carácter |
| `extract_features` | Calcula HOG o vector de píxeles |
| `DatasetSplit` / `build_feature_matrix` | Carga splits y construye matrices de características |
| `TrainedModel` | Ajusta/serializa scaler, PCA y clasificador; predice etiquetas |
| `CharacterRecognizer` | Une preprocesamiento, descriptor e inferencia para la app |
| páginas Streamlit | Interfaz de usuario y presentación de resultados |
"""
)

st.info(
    "Al dibujar el UML, conviene representar por separado la interfaz "
    "(páginas), la lógica de inferencia (`CharacterRecognizer`) y los objetos "
    "del modelo (`TrainedModel`, scaler, PCA y clasificador). También se puede "
    "mostrar el flujo offline de generación de datos y entrenamiento como una "
    "relación distinta de la ruta que ejecuta la aplicación."
)
