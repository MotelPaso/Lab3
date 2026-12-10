# Reconocedor de Caracteres Chinos — Lab 3

Reconocimiento de **20 caracteres chinos** con visión por computador clásica:
preprocesamiento (OpenCV) → descriptores (HOG / píxeles) → PCA → clasificadores
(SVM / KNN / LogReg / RF) → aplicación Streamlit.

El proyecto cubre el **Paso 3**: datos impresos y manuscritos, extracción de
características, reducción de dimensionalidad, entrenamiento, evaluación
dentro de dominio y transferencia entre dominios, y una app con selector de
modelo.

## Vocabulario (20 clases)

`一 二 三 四 五 六 七 八 九 十 人 大 小 上 中 国 学 生 女 水`

## Datos

### Impreso (generado)

4000 PNG (128×128) generados con 14 fuentes Noto CJK, 100 renders base por
clase × 2 variantes, con aumentos de rotación, escala, grosor, desenfoque,
ruido y polaridad.

```bash
.venv/bin/python scripts/generate_printed_dataset.py
```

Salida: `data/printed/images/<carácter>/*.png`, `data/printed/metadata.csv`.

### Manuscrito (CASIA-HWDB)

Se usa el espejo académico de Hugging Face **`UndefinedCpp/casia-char-1`**
(muestras a nivel de carácter, PNG + etiqueta, derivadas de CASIA-HWDB). El
importador descarga **un shard a la vez**, filtra solo las 20 clases y borra
el shard, de modo que no se acumulan los ~8 GB del dataset completo.

```bash
.venv/bin/python scripts/import_casia.py                 # train + test
.venv/bin/python scripts/import_casia.py --splits test   # solo test
.venv/bin/python scripts/import_casia.py --assemble-only # reensamblar caché
```

Salida:

- `data/casia/images/<carácter>/<split>_<escritor>_<n>.png`
- `data/casia/metadata.csv`
- `data/casia/summary.json` (conteos por clase y escritores)
- `data/casia/_cache/<split>/*.pkl` (caché reanudable por shard)

Los escritores se infieren de las filas de símbolos (etiquetas de longitud 2),
que marcan el inicio del bloque de cada escritor en el orden del dataset. El
split train/test es el **oficial** de CASIA; la validación se toma del 15 % de
los escritores de train, sin fuga entre splits.

> **Uso académico.** Las imágenes de CASIA no se redistribuyen en este
> repositorio (`data/` está en `.gitignore`). Citar: Liu, C.-L., Yin, F., Wang,
> D.-H., Wang, Q.-F. *CASIA Online and Offline Chinese Handwriting Databases*,
> ICDAR 2011.

## Splits

```bash
.venv/bin/python scripts/make_splits.py
```

Genera tres familias en `data/splits/`:

| Familia | Train | Validación | Test |
| --- | --- | --- | --- |
| `printed/` | 70 % grupos | 15 % | 15 % |
| `casia/` | escritores oficiales | 15 % escritores | test oficial |
| `combined/` | unión impreso+CASIA | unión | unión |

Todos los splits se agrupan por `group_id` (render impreso o escritor CASIA) y
se verifica que no haya grupos compartidos entre train/val/test.

Los splits CASIA usan los conjuntos oficiales de train/test y reservan el 15 %
de los escritores de train para validación. Los conteos actuales son:

- CASIA: 8334 train, 1482 val, 2829 test.
- Combinado: 11134 train, 2082 val, 3429 test.

## Experimentos

`scripts/run_experiments.py` ejecuta el plan E0–E7:

| ID | Qué compara |
| --- | --- |
| E0 | Línea base: píxeles + SVM (impreso) |
| E1 | Píxeles vs HOG (impreso) |
| E2 | Barrido de componentes PCA sobre HOG |
| E3 | SVM vs KNN vs LogReg vs RF |
| E4 | Dentro de dominio manuscrito (con/sin PCA) |
| E5 | Transferencia impreso→manuscrito y manuscrito→impreso |
| E6 | Combinado con/sin ponderación de fuentes |
| E7 | Comparación final por escenario |

```bash
.venv/bin/python scripts/run_experiments.py --quick   # grilla reducida
.venv/bin/python scripts/run_experiments.py           # grilla completa
.venv/bin/python scripts/run_experiments.py --only E2,E3
```

Salidas:

- `artifacts/experiments.csv` — una fila por configuración con accuracy,
  macro-F1, top-3, tiempos, componentes, varianza explicada y tamaño del modelo.
- `artifacts/confusion_matrices.npz` — matrices 20×20 por configuración.
- `artifacts/experiments_summary.json` — mejor configuración por escenario.

La caché de características queda en `data/cache/` (se reutiliza entre
ejecuciones; usar `--force-features` para reconstruirla).

## Modelos finales y app

```bash
.venv/bin/python scripts/train_final_models.py
.venv/bin/python scripts/make_plots.py
.venv/bin/streamlit run app.py
```

`train_final_models.py` entrena y guarda tres modelos en `artifacts/models/`:

- `printed` — solo datos impresos.
- `handwritten` — solo CASIA.
- `combined` — **modelo por defecto**, impreso + CASIA con ponderación de
  fuentes (cada fuente aporta el 50 % del peso, sin descartar muestras).

Cada carpeta contiene `scaler.joblib`, `pca.joblib`, `model.joblib`,
`config.json` y `metrics.json` (accuracy y macro-F1 en val/test).

Resultados finales de test:

- `printed`: accuracy 1.0000, macro-F1 1.0000.
- `handwritten`: accuracy 0.9615, macro-F1 0.9615.
- `combined`: accuracy 0.9685, macro-F1 0.9685.

La app Streamlit permite subir una imagen o probar ejemplos del dataset y
muestra la predicción con las 5 clases más probables.

## Tests

```bash
.venv/bin/python -m pytest -q
```

Cubren preprocesamiento, representaciones, preprocesado de splits, caché,
ponderación de fuentes, entrenamiento, serialización e inferencia.

## Estructura

```text
├── src/
│   ├── config.py        # clases, rutas, semilla
│   ├── preprocess.py    # pipeline de preprocesamiento
│   ├── features.py      # píxeles y HOG
│   ├── dataset.py       # splits, caché, pesos por muestra
│   ├── train.py         # scaler + PCA + clasificador serializable
│   ├── evaluate.py      # métricas, matriz de confusión, confusiones
│   └── inference.py     # carga de modelos y predicción
├── scripts/
│   ├── generate_printed_dataset.py
│   ├── import_casia.py
│   ├── make_splits.py
│   ├── run_experiments.py
│   ├── train_final_models.py
│   └── make_plots.py
├── tests/
├── app.py               # navegación Streamlit
├── pages/
│   ├── introduccion.py
│   ├── subir_archivo.py
│   ├── ejemplos_dataset.py
│   ├── metodologia.py
│   ├── diagrama_uml.py
│   ├── resultados.py
│   ├── conclusiones.py
│   └── _shared.py       # componentes compartidos de inferencia
├── data/                # generado (ignorado por git)
├── artifacts/           # modelos y resultados (ignorado por git)
├── reports/             # figuras (ignorado por git)
├── PLAN_PASO2.md
└── requirements.txt
```

## Reproducir todo

```bash
uv venv --python 3.13 .venv
uv pip install -r requirements.txt
.venv/bin/python scripts/generate_printed_dataset.py
.venv/bin/python scripts/import_casia.py
.venv/bin/python scripts/make_splits.py
.venv/bin/python scripts/run_experiments.py
.venv/bin/python scripts/train_final_models.py
.venv/bin/python scripts/make_plots.py
.venv/bin/python -m pytest -q
```
