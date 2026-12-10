import json

import numpy as np
import pandas as pd
import streamlit as st

from src import config
from src.evaluate import top_confusions
from src.inference import MODEL_DIRS

st.title("Resultados")
st.write(
    "Esta sección reúne la evaluación de los tres modelos finales y los "
    "experimentos E0–E7. La lectura comienza con una comparación global y luego "
    "permite mirar con más detalle el desempeño por carácter y los errores "
    "recurrentes. Las métricas se leen desde los artefactos generados localmente "
    "por los scripts del proyecto."
)

model_labels = {
    "printed": "Impreso",
    "handwritten": "Manuscrito (CASIA)",
    "combined": "Combinado",
}
model_metrics = {}
for name, directory in MODEL_DIRS.items():
    metrics_path = directory / "metrics.json"
    if metrics_path.exists():
        with metrics_path.open(encoding="utf-8") as file:
            model_metrics[name] = json.load(file)

if not model_metrics:
    st.warning(
        "No se encuentran métricas de modelos locales. Genera los datos, los "
        "splits y los modelos con los comandos descritos en el README."
    )
else:
    if all(name in model_metrics for name in ("printed", "handwritten", "combined")):
        printed_accuracy = model_metrics["printed"]["accuracy"]["test"]
        handwritten_accuracy = model_metrics["handwritten"]["accuracy"]["test"]
        combined_accuracy = model_metrics["combined"]["accuracy"]["test"]
        combined_vs_handwritten = (combined_accuracy - handwritten_accuracy) * 100
        st.markdown(
            "La comparación global muestra el efecto de evaluar en dominios "
            "distintos. El modelo impreso obtiene "
            f"**{printed_accuracy:.2%}** de accuracy de test, el manuscrito "
            f"**{handwritten_accuracy:.2%}** y el combinado **{combined_accuracy:.2%}**. "
            f"En este conjunto de prueba, el modelo combinado supera al manuscrito "
            f"por {combined_vs_handwritten:.2f} puntos porcentuales y conserva "
            "un desempeño cercano al modelo impreso. Esta lectura ayuda a "
            "entender el compromiso entre especializarse en un estilo y cubrir "
            "ambas fuentes."
        )

    columns = st.columns(len(model_metrics))
    for column, (name, metrics) in zip(columns, model_metrics.items()):
        with column:
            top3 = metrics.get("top3_accuracy", {}).get("test")
            top3_text = f"{top3:.2%}" if top3 is not None else "no disponible"
            st.metric(
                model_labels[name],
                f"{metrics['accuracy']['test']:.2%}",
                f"Macro-F1 {metrics['macro_f1']['test']:.2%}",
            )
            st.caption(
                f"En validación: accuracy {metrics['accuracy']['val']:.2%}. "
                f"En test: top-3 accuracy {top3_text}."
            )

    st.subheader("Desempeño por clase")
    st.write(
        "Una métrica agregada puede ocultar que algunos caracteres son más "
        "difíciles que otros. La siguiente tabla ordena las clases desde la "
        "menor accuracy hasta la mayor y permite revisar precisión, recall y "
        "F1 junto con la cantidad de imágenes de test. En clasificación "
        "multiclase de una sola etiqueta, el accuracy por clase coincide con "
        "el recall de esa clase: indica qué proporción de sus ejemplos reales "
        "fue reconocida correctamente."
    )
    model_name = st.selectbox(
        "Modelo",
        list(model_metrics),
        format_func=lambda name: model_labels[name],
        key="results_model",
    )
    per_class = pd.DataFrame(model_metrics[model_name]["per_class"]["test"])
    per_class["pinyin"] = per_class["label"].map(
        lambda label: config.CLASS_INFO[label]["pinyin"]
    )
    per_class = per_class.sort_values("accuracy").rename(
        columns={
            "label": "Carácter",
            "pinyin": "Pinyin",
            "accuracy": "Accuracy",
            "precision": "Precisión",
            "recall": "Recall",
            "f1": "F1",
            "support": "Muestras test",
        }
    )
    st.dataframe(
        per_class[
            ["Carácter", "Pinyin", "Accuracy", "Precisión", "Recall", "F1", "Muestras test"]
        ].style.format(
            {
                "Accuracy": "{:.1%}",
                "Precisión": "{:.1%}",
                "Recall": "{:.1%}",
                "F1": "{:.1%}",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Las clases se ordenan por accuracy de test; la columna de soporte "
        "indica cuántas muestras reales contribuyen a cada fila."
    )

experiments_path = config.ARTIFACTS_DIR / "experiments.csv"
if experiments_path.exists():
    st.subheader("Experimentos E0–E7")
    st.write(
        "Los experimentos descomponen la evaluación por pregunta: primero "
        "comparan píxeles y HOG, después estudian PCA y clasificadores, y "
        "finalmente analizan la transferencia entre dominios y el entrenamiento "
        "combinado. La tabla resume la configuración con mayor accuracy "
        "registrada para cada experimento y presenta sus métricas junto a las "
        "decisiones de representación, clasificador y ponderación."
    )
    experiments = pd.read_csv(experiments_path)
    best_indices = experiments.groupby("experiment")["accuracy"].idxmax()
    best = experiments.loc[best_indices].sort_values("experiment")
    display_columns = [
        column
        for column in (
            "experiment",
            "scenario",
            "representation",
            "pca_k",
            "classifier",
            "weights",
            "accuracy",
            "macro_f1",
            "top3_accuracy",
        )
        if column in best.columns
    ]
    experiment_view = best[display_columns].rename(
        columns={
            "experiment": "Experimento",
            "scenario": "Escenario",
            "representation": "Representación",
            "pca_k": "PCA",
            "classifier": "Clasificador",
            "weights": "Pesos",
            "accuracy": "Accuracy",
            "macro_f1": "Macro-F1",
            "top3_accuracy": "Top-3",
        }
    )
    metric_formats = {
        column: "{:.2%}"
        for column in ("Accuracy", "Macro-F1", "Top-3")
        if column in experiment_view.columns
    }
    st.dataframe(
        experiment_view.style.format(metric_formats),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Este resumen sirve para explorar los resultados registrados. Como "
        "varias configuraciones se evaluaron sobre los mismos conjuntos de "
        "test, la tabla debe interpretarse como comparación experimental y no "
        "como una estimación independiente de generalización."
    )
else:
    st.info(
        "El CSV de experimentos no está presente. Al ejecutar E0–E7 se generará "
        "el archivo que alimenta esta comparación."
    )

confusion_path = config.ARTIFACTS_DIR / "confusion_matrices.npz"
if confusion_path.exists():
    keys_by_model = {
        "printed": "E7_printed_hog_pca64_svm",
        "handwritten": "E7_handwritten_hog_pca64_svm",
        "combined": "E7_combined_hog_pca64_svm_source_balanced",
    }
    with np.load(confusion_path) as matrices:
        available = [name for name in model_metrics if keys_by_model[name] in matrices.files]
    if available:
        selected = st.selectbox(
            "Matriz — modelo",
            available,
            format_func=lambda name: model_labels[name],
            key="confusion_model",
        )
        with np.load(confusion_path) as matrices:
            matrix = matrices[keys_by_model[selected]]
        pairs = top_confusions(matrix, n=10)
        st.subheader("Errores más frecuentes")
        if pairs.empty:
            st.success("No aparecen confusiones entre clases en esta matriz.")
        else:
            leading_pair = pairs.iloc[0]
            st.write(
                f"La confusión más frecuente en este escenario es clasificar "
                f"**{leading_pair['true']}** como **{leading_pair['predicted']}** "
                f"({int(leading_pair['count'])} casos). La tabla muestra además "
                "la proporción de errores respecto del total de ejemplos de "
                "cada clase real, lo que ayuda a distinguir una confusión "
                "frecuente por volumen de otra especialmente problemática "
                "para una clase."
            )
            pairs = pairs.rename(
                columns={
                    "true": "Real",
                    "predicted": "Predicción",
                    "count": "Casos",
                    "rate": "Proporción de la clase real",
                }
            )
            st.dataframe(
                pairs.style.format({"Proporción de la clase real": "{:.1%}"}),
                hide_index=True,
                width="stretch",
            )
else:
    st.info(
        "No está disponible la matriz de confusión local. Se genera al ejecutar "
        "`scripts/run_experiments.py`; sin ese archivo no se pueden resumir aquí "
        "los pares de caracteres confundidos."
    )

st.markdown(
    """
**Cómo interpretar los scores.** Las puntuaciones de SVM se derivan de su
función de decisión y se normalizan para ordenar las alternativas del top-5.
No son probabilidades calibradas. Por eso se interpretan como una medida
relativa dentro de las clases que el modelo conoce, y no como garantía de que
una imagen desconocida pertenezca a ese vocabulario.
"""
)
