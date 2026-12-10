# Laboratorio 3 de Programación Científica

Clasificación de 20 caracteres chinos con técnicas clásicas de visión por computador y una interfaz multipágina hecha con Streamlit.

El pipeline combina preprocesamiento con OpenCV, descriptores HOG o píxeles, reducción dimensional con PCA y clasificadores de scikit-learn.

## Funcionalidades

- Modelos para caracteres impresos, manuscritos y datos combinados.
- Carga de imágenes para obtener una predicción y sus cinco mejores clases.
- Exploración de ejemplos impresos y manuscritos del conjunto de test.
- Información de cada clase: carácter, pinyin y significado.

## Vocabulario

El proyecto reconoce estos 20 caracteres de nivel HSK1 (A1):

`一 二 三 四 五 六 七 八 九 十 人 大 小 上 中 国 学 生 女 水`

## Requisitos

- Python 3.13
- [uv](https://docs.astral.sh/uv/)
- Conexión a Internet para descargar CASIA desde Hugging Face.
- Fuentes Noto CJK instaladas si se va a generar el dataset impreso.

## Instalación

Desde la raíz del proyecto:

```bash
uv venv --python 3.13 .venv
uv pip install -r requirements.txt
```

## Preparar los datos y entrenar modelos

Los conjuntos de datos, splits, cachés y modelos se generan localmente y están
excluidos del repositorio. Antes de usar las páginas de predicción, genera los
datos y entrena los modelos:

```bash
# Crear 4000 imágenes impresas
.venv/bin/python scripts/generate_printed_dataset.py

# Descargar e importar las clases seleccionadas de CASIA-HWDB
.venv/bin/python scripts/import_casia.py

# Crear los splits de impreso, CASIA y combinado
.venv/bin/python scripts/make_splits.py

# Entrenar los modelos impreso, manuscrito y combinado
.venv/bin/python -m scripts.train_final_models
```

El modelo combinado usa ponderación por fuente para equilibrar la contribución
de datos impresos y manuscritos sin descartar muestras.

### Datos CASIA-HWDB

El importador utiliza el dataset
[`UndefinedCpp/casia-char-1`](https://huggingface.co/datasets/UndefinedCpp/casia-char-1),
filtra las 20 clases y procesa un shard a la vez. Se usan los conjuntos oficiales
de train/test; el 15 % de los escritores de train se reserva para validación.

Las imágenes de CASIA no se incluyen en este repositorio. Referencia: Liu, C.-L., Yin, F., Wang, D.-H. y Wang, Q.-F.,
_CASIA Online and Offline Chinese Handwriting Databases_, ICDAR 2011.

## Ejecutar la aplicación

```bash
.venv/bin/streamlit run app.py
```

## Uso

- **Subir archivo:** carga una imagen de un solo carácter para ver su
  preprocesamiento, predicción y top-5.
- **Ejemplos del dataset:** selecciona ejemplos impresos o manuscritos; los
  ejemplos y la predicción aparecen en columnas separadas.
- En ambas páginas se puede elegir entre los modelos disponibles.
- La inferencia muestra las etapas del preprocesamiento, la accuracy de
  validación de la clase predicha y una proyección sobre los dos primeros
  componentes PCA con vectores de soporte como referencia.

El aviso de baja confianza usa un umbral heurístico derivado del percentil 5 de
las puntuaciones más altas en ejemplos correctamente clasificados del split de
validación. No es un detector de caracteres desconocidos ni una garantía de que
la imagen pertenezca a las 20 clases. Las puntuaciones SVM tampoco son
probabilidades calibradas.

Las páginas **Metodología** y **Diagrama UML** describen en texto el pipeline y
los componentes del sistema. **Resultados** muestra métricas de los modelos,
comparación E0–E7 y errores frecuentes cuando están disponibles los artefactos
locales; **Conclusiones** resume resultados y limitaciones.

## Experimentos

El script `scripts/run_experiments.py` implementa experimentos E0–E7 para
comparar representaciones, componentes PCA, clasificadores, dominios y
ponderación de fuentes:

```bash
.venv/bin/python scripts/run_experiments.py --quick
.venv/bin/python scripts/run_experiments.py
.venv/bin/python scripts/run_experiments.py --only E4,E5,E6,E7
```

Los resultados se guardan en `artifacts/experiments.csv`,
`artifacts/experiments_summary.json` y `artifacts/confusion_matrices.npz`.
Las matrices de características se cachean en `data/cache/`; se puede forzar su
reconstrucción con `--force-features`.

## Resultados actuales

Accuracy y macro-F1 en el conjunto de test:

| Modelo             | Accuracy | Macro-F1 |
| ------------------ | -------: | -------: |
| Impreso            |   1.0000 |   1.0000 |
| Manuscrito (CASIA) |   0.9615 |   0.9615 |
| Combinado          |   0.9685 |   0.9685 |

El modelo combinado usa HOG, PCA con 64 componentes y SVM. La confianza que se
muestra para SVM es una transformación de sus scores de decisión y sirve como
indicador relativo, no como probabilidad calibrada.

## Tests

```bash
.venv/bin/python -m pytest -q
```

## Estructura

```text
├── app.py                 # configuración y navegación multipágina
├── pages/
│   ├── 0_introduccion.py
│   ├── 1_subir_archivo.py
│   ├── 2_ejemplos_dataset.py
│   ├── 3_metodologia.py
│   ├── 4_diagrama_uml.py
│   ├── 5_resultados.py
│   ├── 6_conclusiones.py
│   └── _shared.py          # componentes compartidos de la app
├── src/                    # preprocesamiento, datos, modelos e inferencia
├── scripts/                # generación de datos, experimentos y entrenamiento
├── tests/
├── requirements.txt
└── README.md
```
