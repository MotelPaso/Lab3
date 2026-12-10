import streamlit as st

st.title("Conclusiones")

st.markdown(
    """
## Lectura general de los resultados

El trabajo muestra que un flujo clásico de visión por computador puede
reconocer con buen desempeño un vocabulario acotado de caracteres chinos, sin
recurrir a un motor OCR de caja negra ni a redes neuronales. El sistema
preprocesa cada imagen, extrae descriptores HOG, reduce su dimensión con PCA y
entrega la representación resultante a un clasificador SVM. Esta secuencia
permite explicar qué transformación recibe la imagen en cada etapa y comparar
experimentalmente las decisiones de representación y clasificación.

Los resultados de test reflejan tanto las fortalezas como las diferencias
entre los dominios. El modelo impreso obtiene **100 % de accuracy**, el modelo
manuscrito **96,15 %** y el combinado **96,85 %**. El resultado perfecto en
impreso debe leerse en el contexto de un conjunto sintético generado con un
vocabulario y unas transformaciones definidos de antemano; no implica que el
sistema pueda reconocer cualquier fuente, estilo de impresión o calidad de
imagen. En manuscrito, el conjunto CASIA contiene variación entre escritores,
lo que hace la evaluación más cercana a cambios reales de trazo.

La transferencia entre estilos deja una conclusión adicional: el cambio de
dominio no es simétrico. Al entrenar con manuscritos y evaluar imágenes
impresas se obtuvo **91,50 %** de accuracy; en la dirección opuesta, entrenar
con impresos y evaluar manuscritos alcanzó **54,26 %**. Esto indica que las
características aprendidas a partir de trazos manuscritos pueden adaptarse
mejor al estilo impreso que las aprendidas solo desde fuentes tipográficas al
estilo manuscrito. Para una aplicación que recibe ambos tipos de entrada, el
entrenamiento combinado es por tanto una alternativa razonable: en test obtuvo
**96,85 %** de accuracy, un resultado cercano al modelo manuscrito y que cubre
las dos fuentes.

El uso conjunto de accuracy y macro-F1 permite evitar una lectura basada en un
solo número. Accuracy resume cuántas predicciones totales son correctas,
mientras macro-F1 promedia el equilibrio entre precisión y recall clase por
clase, otorgando el mismo peso a cada carácter. La tabla de resultados y el
análisis de confusiones deben utilizarse para identificar qué caracteres
concretos siguen siendo difíciles y no solo para comparar los promedios.

## Alcance y limitaciones

El reconocedor está diseñado para **una imagen con un solo carácter** dentro
de un vocabulario de 20 clases. No segmenta frases ni reconoce caracteres que
no pertenezcan a esas clases. Aunque la aplicación muestra el score relativo
de las alternativas y puede advertir si cae bajo un umbral derivado de
validación, esa advertencia no constituye un detector fiable de entradas
desconocidas: una imagen fuera de dominio todavía puede recibir un score alto.
En particular, los valores SVM se calculan transformando sus puntuaciones de
decisión para ordenar el top-5; no son probabilidades calibradas.

El conjunto impreso, al ser sintético, no cubre toda la variedad de documentos
reales. Por su parte, CASIA-HWDB se utiliza con fines académicos y sus imágenes
no se incluyen en el repositorio. Por esta razón, los resultados y la
disponibilidad de modelos dependen de generar o importar localmente los datos
y artefactos indicados en el README. Estas condiciones son importantes para
reproducir la aplicación y para evitar generalizar las métricas más allá de
los conjuntos evaluados.

## Referencias

La fuente de escritura manuscrita utilizada es CASIA-HWDB. Su referencia es
Liu, C.-L., Yin, F., Wang, D.-H. y Wang, Q.-F., *CASIA Online and Offline
Chinese Handwriting Databases*, ICDAR 2011. Para la importación se emplea el
espejo académico [`UndefinedCpp/casia-char-1`](https://huggingface.co/datasets/UndefinedCpp/casia-char-1).
La implementación de PCA y los clasificadores se apoya en
[scikit-learn](https://scikit-learn.org/stable/).
"""
)
